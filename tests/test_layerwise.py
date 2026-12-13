"""The layerwise comparison with transcoders (12 Dec): a neuron mask trained on reconstruction alone, each layer by
itself; the same single-layer scoring for it as a transcoder gets; and a transcoder's affine skip."""

import copy

import pytest
import torch

from lsae.config import DictionarySection, NeuronMaskSection, RunConfig, SiteSection
from lsae.data.fused import forward
from lsae.data.tokens import save_token_file
from lsae.evaluation.mask import evaluate_layer, evaluate_layers, solve_layer_scale
from lsae.evaluation.metrics import evaluate
from lsae.run import evaluate_run, execute
from lsae.trainables.base import Batch
from lsae.trainables.dictionary import Dictionary
from lsae.trainables.mask import NeuronMask

from conftest import BASE_CONFIG
from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled

POINTS = ("mlp_post", "ln2_normalized", "mlp_out")


def tokens(n=8, seed=0):
    return torch.from_numpy(tiny_tokens(n, seed=seed)).long()


def layerwise(model, mask=None, layers=None, train="correction", **more):
    section = NeuronMaskSection.model_validate({
        "kind": "neuron_mask", "mask": mask or {"kind": "topk_layer", "k": [3, 5]}, "calibration_batches": 2,
        "correction": "recon_skip", "train": train, "off_value": "mean", "loss": "fvu", "layers": layers, **more})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


def unsettle_correction(m):
    with torch.no_grad():
        m.correction_weight.normal_(0, 0.05)
        m.correction_bias.normal_(0, 0.05)
        m.correction_recon.add_(0.05 * torch.randn_like(m.correction_recon))
    return m


THRESHOLD = {"kind": "threshold", "bandwidth": 0.5, "initial_active": 8.0, "units": "layer_cut"}


# ------------------------------------------------------------------ the loss


@pytest.mark.parametrize("make", [tiny_model, tiny_gated_model])
def test_the_layerwise_loss_is_the_sum_of_each_layers_fvu_on_the_unmodified_input(make):
    model = unsettled(make())
    m = unsettle_correction(layerwise(model))
    t = tokens(seed=3)
    cap = forward(model, t, capture={(layer, p) for layer in range(2) for p in POINTS}).captured
    expected = []
    for layer, k in enumerate((3, 5)):
        acts = cap[layer, "mlp_post"]
        deviation = acts - m.baseline[layer]
        keep = torch.zeros_like(acts, dtype=torch.bool).scatter_(-1, deviation.abs().topk(k, dim=-1).indices, True)
        mlp = model.blocks[layer].mlp
        y = (m.baseline[layer] + deviation * keep) @ mlp.W_out + mlp.b_out
        y = y @ m.correction_recon[layer] + cap[layer, "ln2_normalized"] @ m.correction_weight[layer] + m.correction_bias[layer]
        target = cap[layer, "mlp_out"][:, 1:]
        expected.append(float((y[:, 1:] - target).pow(2).sum() / (target - target.mean((0, 1))).pow(2).sum()))
    out = m.training_step(t)
    assert out.task_loss.item() == pytest.approx(sum(expected), rel=1e-4)
    assert out.metrics["fvu_l0"] == pytest.approx(expected[0], rel=1e-4)
    assert out.metrics["fvu_l1"] == pytest.approx(expected[1], rel=1e-4)
    assert out.metrics["active_l0"] == 3.0 and out.metrics["active_l1"] == 5.0
    assert out.counts["active_l1"].hard.shape == (8 * 11,)
    assert "kl" not in out.metrics and out.n_tokens == 8 * 11


def test_only_the_named_layers_are_trained_and_the_model_is_run_no_further_than_the_last_of_them():
    model = unsettled(tiny_model())
    m = layerwise(model, layers=[0])
    assert m.layers == [0]
    captured = m.capture_layers(tokens(seed=2))
    assert {layer for layer, _ in captured} == {0}
    out = m.training_step(tokens(seed=2))
    assert set(out.counts) == {"active_l0", "active"} and "fvu_l1" not in out.metrics
    out.task_loss.backward()
    assert bool((m.correction_recon.grad[0] != 0).any()) and not bool((m.correction_recon.grad[1] != 0).any())


def test_the_reconstruction_reaches_the_thresholds_of_a_layerwise_run():
    model = unsettled(tiny_gated_model())
    m = layerwise(model, mask=THRESHOLD, train="both", correction_lr=1e-3)
    out = m.training_step(tokens(seed=2))
    out.task_loss.backward()
    assert bool((m.threshold.grad != 0).any())
    # the count carries the estimator's gradient too, so that a multiplier can hold each layer at its budget
    m.zero_grad()
    m.training_step(tokens(seed=2)).counts["active_l1"].ste.mean().backward()
    assert bool((m.threshold.grad[1] != 0).any()) and not bool((m.threshold.grad[0] != 0).any())


def test_a_layerwise_run_calibrates_every_layer_on_the_unmodified_model():
    model = unsettled(tiny_model())
    calibration = [tokens(seed=0), tokens(seed=1)]
    m = layerwise(model, mask=THRESHOLD, train="both")
    for layer in range(2):  # on unmodified activations each layer starts at exactly its share of the budget
        kept = 0.0
        for t in calibration:
            acts = forward(model, t, capture={(layer, "mlp_post")}).captured[layer, "mlp_post"]
            kept += m._mask_layer(layer, acts, None, training=False)[1][:, 1:].sum().item()
        assert kept / (2 * 8 * 11) == pytest.approx(4.0, abs=0.02)
    assert m.layer_budget(0) == 4.0
    assert layerwise(model).layer_budget(1) == 5.0


def test_a_tracked_cut_off_follows_the_unmodified_activations_in_a_layerwise_run():
    model = unsettled(tiny_model())
    m = layerwise(model, mask={**THRESHOLD, "track_cut": 0.5})
    before = m.scale.clone()
    m.training_step(tokens(seed=5))
    assert not torch.equal(m.scale, before)
    assert m.threshold.requires_grad is False


# ------------------------------------------------------------------ scoring


class _LayerAsTranscoder:
    """A mask's layer behind a transcoder's interface, for ``evaluation.metrics.evaluate``: the MLP input in, what
    the sparse layer writes out. Only for the plain test model, whose neurons are gelu(x W_in + b_in)."""

    def __init__(self, model, mask, layer):
        self.model, self.mask, self.layer = model, mask, layer

    def reconstruct(self, x_in):
        mlp = self.model.blocks[self.layer].mlp
        acts = torch.nn.functional.gelu(x_in @ mlp.W_in + mlp.b_in)
        captured = {(self.layer, "mlp_post"): acts[None], (self.layer, "ln2_normalized"): x_in[None]}
        y_hat, _ = self.mask.reconstruct_layer(self.layer, captured, training=False)
        kept = self.mask._mask_layer(self.layer, acts[None], None, training=False)[2]
        return y_hat[0], kept[0].float()


@pytest.mark.parametrize("layer", [0, 1])
def test_a_layer_is_scored_exactly_as_a_transcoder_at_the_same_site_would_be(layer):
    model = unsettled(tiny_model())
    m = unsettle_correction(layerwise(model))
    rows = tiny_tokens(16, seed=5)
    ours = evaluate_layer(model, m, layer, rows, batch_contexts=8, drop_first_position=True, device="cpu")
    site = SiteSection(input=f"blocks.{layer}.ln2.hook_normalized", target=f"blocks.{layer}.hook_mlp_out")
    theirs = evaluate(model, _LayerAsTranscoder(model, m, layer), rows, site, batch_contexts=8,
                      drop_first_position=True, spliced_loss=True, device="cpu")
    assert ours["tokens"] == theirs["tokens"] == 16 * 11
    assert ours["fvu"] == pytest.approx(theirs["fvu"], rel=1e-4)
    assert ours["kl"] == pytest.approx(theirs["kl"], rel=1e-3, abs=1e-7)
    assert ours["ce_delta"] == pytest.approx(theirs["ce_delta"], rel=1e-3, abs=1e-6)
    assert ours["active"] == pytest.approx(theirs["l0"]) == (3.0, 5.0)[layer]
    assert ours["kl"] > 0


def test_a_layer_that_keeps_everything_writes_the_models_own_output():
    model = unsettled(tiny_gated_model())
    m = layerwise(model, mask=THRESHOLD, train="both")
    with torch.no_grad():
        m.threshold.fill_(0.0)
    scored = evaluate_layer(model, m, 1, tiny_tokens(16, seed=5), batch_contexts=8, drop_first_position=True, device="cpu")
    assert scored["fvu"] == pytest.approx(0.0, abs=1e-8) and scored["kl"] == pytest.approx(0.0, abs=1e-6)
    assert scored["active"] == pytest.approx(32.0, rel=0.05)


def test_each_layer_is_scored_at_its_own_budget():
    model = unsettled(tiny_model())
    m = layerwise(model, mask=THRESHOLD, train="both")
    with torch.no_grad():
        m.threshold.mul_(torch.tensor([[0.6], [1.7]]))  # one layer keeps too many, the other too few
    rows = tiny_tokens(64, seed=7)
    solved = solve_layer_scale(model, m, 0, rows, batch_contexts=8, first=1, target=4.0, tolerance=0.01)
    assert solved["active"] == pytest.approx(4.0, rel=0.01) and solved["gate_scale"] > 1.0
    assert m.gate_scale == 1.0
    plain = evaluate_layers(model, m, rows, 8, True, "cpu")["layers"]
    assert plain["0"]["active"] > 4.4 and plain["1"]["active"] < 3.6 and "gate_scale" not in plain["0"]
    matched = evaluate_layers(model, m, rows, 8, True, "cpu", solve_on=rows, tolerance=0.01)["layers"]
    for layer in ("0", "1"):
        assert matched[layer]["active"] == pytest.approx(4.0, rel=0.01) and matched[layer]["budget"] == 4.0
    assert matched["0"]["gate_scale"] > 1.0 > matched["1"]["gate_scale"]
    top = layerwise(model)   # a top-k layer keeps what it keeps
    assert solve_layer_scale(model, top, 1, rows, 8, 1, 5.0) == {"gate_scale": 1.0, "active": 5.0}


# ------------------------------------------------------------------ through the loop


def layerwise_cfg(tmp_path, mask, terms, train, name="unit-layerwise", layers=None) -> RunConfig:
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(2024), source={})
    d = copy.deepcopy(BASE_CONFIG)
    d["run"].update({"name": name, "arm": "L", "out_dir": str(tmp_path / "runs")})
    d["site"] = None
    d["data"].update({"token_file": str(tmp_path / "tokens.npy"), "train": [0, 2000], "val": [2000, 2008],
                      "test": [2008, 2024], "batch_contexts": 8})
    d["trainable"] = {"kind": "neuron_mask", "calibration_batches": 2, "mask": mask, "correction": "recon_skip",
                      "train": train, "off_value": "mean", "loss": "fvu", "layers": layers}
    if train == "both":
        d["trainable"]["correction_lr"] = 2e-3
    d["objective"] = {"terms": terms}
    d["optim"].update({"lr": 2e-2, "train_contexts": 1600, "warmup_steps": 10, "max_grad_norm": None})
    d["log"]["every_steps"] = 1
    d["eval"] = {"split": "test", "contexts": 16, "batch_contexts": 8, "spliced_loss": False,
                 "matched": {"target_l0": 8.0, "split": "val", "contexts": 8, "tolerance": 0.02}}
    return RunConfig.model_validate(d)


def test_a_layerwise_run_trains_holds_each_layer_at_its_budget_and_is_scored_layer_by_layer(tmp_path):
    pi = {"kind": "pi", "step_size": 0.5, "proportional_gain": 0.5, "initial": 0.0}
    terms = [{"count": f"active_l{layer}", "target": 4.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
              "controller": pi} for layer in (0, 1)]
    model = unsettled(tiny_model())
    final = execute(layerwise_cfg(tmp_path, THRESHOLD, terms, "both"), model=model)
    assert final["steps"] == 200 and final["tokens"] == 200 * 8 * 11
    for layer in ("0", "1"):
        scored, matched = final["eval"]["layers"][layer], final["eval_matched"]["layers"][layer]
        assert 0.0 < scored["fvu"] < 1.0 and scored["kl"] > 0
        assert scored["active"] < 6.0                       # the multiplier held the layer near its budget of 4
        # the scale is solved on the validation rows; the test rows it is scored on are other tokens
        assert matched["solved_active"] == pytest.approx(4.0, rel=0.03) and matched["budget"] == 4.0
        assert matched["active"] == pytest.approx(4.0, rel=0.15)
    again = evaluate_run(tmp_path / "runs" / "unit-layerwise", model=model)
    assert again["layers"]["1"]["fvu"] == pytest.approx(final["eval"]["layers"]["1"]["fvu"], rel=1e-5)


def test_training_the_correction_of_a_top_k_layer_lowers_its_reconstruction_error(tmp_path):
    model = unsettled(tiny_model())
    cfg = layerwise_cfg(tmp_path, {"kind": "topk_layer", "k": [4, 4]}, [], "correction", layers=[1])
    untrained = layerwise(model, mask={"kind": "topk_layer", "k": [4, 4]}, layers=[1])
    before = evaluate_layer(model, untrained, 1, tiny_tokens(2024)[2008:], 8, True, "cpu")
    final = execute(cfg, model=model)
    assert list(final["eval"]["layers"]) == ["1"]
    assert final["eval"]["layers"]["1"]["fvu"] < before["fvu"]
    assert final["eval_matched"]["layers"]["1"]["active"] == 4.0


# ------------------------------------------------------------------ configuration


def test_layers_belong_to_a_layerwise_run_and_a_layerwise_run_to_a_mask_it_can_score():
    base = {"kind": "neuron_mask", "mask": {"kind": "topk_layer", "k": [3, 5]}, "calibration_batches": 2,
            "correction": "recon_skip", "train": "correction"}
    with pytest.raises(ValueError, match="layerwise"):
        NeuronMaskSection.model_validate({**base, "layers": [0]})
    with pytest.raises(ValueError, match="distinct"):
        NeuronMaskSection.model_validate({**base, "loss": "fvu", "layers": [1, 1]})
    with pytest.raises(ValueError, match="correction"):
        NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": base["mask"], "calibration_batches": 2, "loss": "fvu"})
    with pytest.raises(ValueError, match="threshold or a per-layer top-k"):
        NeuronMaskSection.model_validate({**base, "loss": "fvu", "mask": {"kind": "topk_pooled", "k": 8, "score": "scaled"}})
    section = NeuronMaskSection.model_validate({**base, "loss": "fvu", "layers": [5]})
    with pytest.raises(ValueError, match="does not have"):
        NeuronMask(section, tiny_model(), first_position=1)


# ------------------------------------------------------------------ a transcoder's skip


def transcoder(skip, seed=0):
    section = copy.deepcopy(BASE_CONFIG["trainable"])
    section.update({"activation": {"kind": "topk", "k": 4}, "calibration": None, "pre_bias": False, "skip": skip})
    torch.manual_seed(seed)
    return Dictionary(DictionarySection.model_validate(section), d_in=16, d_out=16)


def pair(seed=1):
    g = torch.Generator().manual_seed(seed)
    x = 3.0 * torch.randn(200, 16, generator=g)
    return Batch(x_in=x, x_tgt=torch.tanh(x) + 0.5 * x)


def test_a_skip_starts_at_zero_so_the_transcoder_starts_as_it_would_without_one():
    plain, skipped = transcoder(False), transcoder(True)
    assert "W_skip" not in plain.state_dict() and torch.count_nonzero(skipped.W_skip) == 0
    b = pair()
    for m in (plain, skipped):
        m.fit_scales([b])
    assert torch.equal(plain.reconstruct(b.x_in)[0], skipped.reconstruct(b.x_in)[0])
    assert plain.training_step(b).task_loss.item() == skipped.training_step(b).task_loss.item()


def test_the_skip_adds_a_linear_map_of_the_normalised_input_and_is_trained():
    m = transcoder(True)
    b = pair()
    m.fit_scales([b])
    without = m.reconstruct(b.x_in)[0]
    m.training_step(b).task_loss.backward()
    assert bool((m.W_skip.grad != 0).any())
    with torch.no_grad():
        m.W_skip.normal_(0, 0.1)
    expected = without + (b.x_in / m.in_scale) @ m.W_skip * m.out_scale
    assert torch.allclose(m.reconstruct(b.x_in)[0], expected, atol=1e-5)
    loss = m.training_step(b)
    y = b.x_tgt / m.out_scale
    assert loss.metrics["mse"] == pytest.approx(float(((expected / m.out_scale) - y).pow(2).mean()), rel=1e-4)


def test_a_skip_transcoder_trains_on_a_gated_rms_model_and_is_scored_at_the_same_site(tmp_path):
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(88), source={})
    d = copy.deepcopy(BASE_CONFIG)
    d["run"].update({"name": "unit-tc", "out_dir": str(tmp_path / "runs")})
    d["data"]["token_file"] = str(tmp_path / "tokens.npy")
    d["site"] = {"input": "blocks.1.ln2.hook_normalized", "target": "blocks.1.hook_mlp_out"}
    d["trainable"].update({"activation": {"kind": "topk", "k": 4}, "calibration": None, "pre_bias": False,
                           "tied_init": False, "skip": True})
    d["objective"] = {"terms": []}
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_gated_model()))
    assert final["eval"]["l0"] <= 4.0 and 0.0 < final["eval"]["fvu"] and final["eval"]["kl"] > 0
    state = torch.load(tmp_path / "runs" / "unit-tc" / "checkpoint.pt", weights_only=True)["trainable"]
    assert bool((state["W_skip"] != 0).any())


# ------------------------------------------------------------------ the quick test's configs


def test_the_quick_tests_neuron_arms_are_the_reported_configs_with_only_the_layerwise_changes():
    import yaml
    from pathlib import Path

    from lsae.experiments import layerwise as lw

    root = Path(__file__).resolve().parents[1]
    for arm, template in lw.TEMPLATES.items():
        ours, reported = lw.neuron_config(arm, root), yaml.safe_load((root / template).read_text())
        RunConfig.model_validate(ours)
        assert ours["trainable"]["loss"] == "fvu" and ours["trainable"]["layers"] == [4, 12, 23]
        for section in ("model", "data"):
            assert ours[section] == reported[section]
        for key in ("lr", "betas", "eps", "schedule", "warmup_steps", "min_lr_factor", "max_grad_norm"):
            assert ours["optim"][key] == reported["optim"][key]
        same = {k: v for k, v in ours["trainable"].items() if k not in ("loss", "layers", "mask")}
        assert same == {k: v for k, v in reported["trainable"].items() if k != "mask"}
        mask = {k: v for k, v in ours["trainable"]["mask"].items() if k != "average_from_step"}
        assert mask == {k: v for k, v in reported["trainable"]["mask"].items() if k != "average_from_step"}
        assert ours["optim"]["train_contexts"] == lw.CONTEXTS and "probe" not in ours["log"]
    method = lw.neuron_config("method", root)
    assert [t["count"] for t in method["objective"]["terms"]] == ["active_l4", "active_l12", "active_l23"]
    assert all(t["target"] == 64.0 for t in method["objective"]["terms"])
    assert lw.neuron_config("topk", root)["objective"]["terms"] == []


def test_the_quick_tests_transcoders_read_the_same_tokens_and_are_scored_on_the_same_rows():
    from pathlib import Path

    from lsae.experiments import layerwise as lw

    root = Path(__file__).resolve().parents[1]
    configs = lw.quick_configs(root)
    assert len(configs) == 6 and len({c["run"]["name"] for c in configs}) == 6
    ours = lw.neuron_config("method", root)
    for layer in lw.LAYERS:
        tc = lw.transcoder_config(layer, root)
        RunConfig.model_validate(tc)
        assert tc["site"] == {"input": f"blocks.{layer}.ln2.hook_normalized", "target": f"blocks.{layer}.hook_mlp_out"}
        assert tc["trainable"]["n_latents"] == 16 * 1024 and tc["trainable"]["activation"] == {"kind": "topk", "k": 64}
        assert tc["trainable"]["skip"] is True and tc["trainable"]["aux"]["coefficient"] == 1 / 32
        for key in ("token_file", "token_sha256", "train", "train_more", "val", "test", "order_seed", "drop_first_position"):
            assert tc["data"][key] == ours["data"][key]
        assert tc["optim"]["train_contexts"] == ours["optim"]["train_contexts"] == 80_000
        assert (tc["eval"]["split"], tc["eval"]["contexts"]) == (ours["eval"]["split"], ours["eval"]["contexts"])
        assert tc["eval"]["spliced_loss"] is True and tc["model"] == ours["model"]


# ------------------------------------------------------------------ a transcoder's input bias


def centred(seed=0, **more):
    section = copy.deepcopy(BASE_CONFIG["trainable"])
    section.update({"activation": {"kind": "topk", "k": 4}, "calibration": None, "pre_bias": False,
                    "tied_init": False, "input_bias": "mean", **more})
    torch.manual_seed(seed)
    return Dictionary(DictionarySection.model_validate(section), d_in=16, d_out=16)


def test_the_input_bias_starts_at_the_mean_normalised_input_and_is_subtracted_before_the_encoder():
    m = centred()
    g = torch.Generator().manual_seed(3)
    x = torch.randn(300, 16, generator=g) + 5.0 * torch.arange(16.0)   # a large mean, as after a norm layer
    b = Batch(x_in=x, x_tgt=torch.tanh(x))
    m.fit_scales([b])
    assert torch.allclose(m.b_in, x.mean(0) / m.in_scale, atol=1e-5)
    assert torch.allclose(m._pre(x), (x / m.in_scale - m.b_in) @ m.W_enc.T + m.b_enc, atol=1e-5)
    assert m._pre(x).mean().abs() < 0.05                 # the common part of the input no longer reaches the encoder
    m.training_step(b).task_loss.backward()
    assert bool((m.b_in.grad != 0).any())
    plain = transcoder(False)
    assert "b_in" not in plain.state_dict() and "b_in" in m.state_dict()


def test_the_input_bias_is_for_a_dictionary_without_a_pre_bias():
    section = copy.deepcopy(BASE_CONFIG["trainable"])
    with pytest.raises(ValueError, match="pre_bias already"):
        DictionarySection.model_validate({**section, "input_bias": "mean"})


def test_the_fair_runs_centre_the_transcoders_input_and_give_every_arm_all_the_training_rows():
    from pathlib import Path

    from lsae.experiments import layerwise as lw

    root = Path(__file__).resolve().parents[1]
    configs = {c["run"]["name"]: c for c in lw.fair_configs(root)}
    assert len(configs) == 9
    quick = {c["run"]["name"] for c in lw.quick_configs(root)}
    assert not quick & set(configs)                       # no run of the quick test is replaced
    for name, c in configs.items():
        RunConfig.model_validate(c)
        assert c["optim"]["train_contexts"] == 296_992 and c["optim"]["train_contexts"] % c["data"]["batch_contexts"] == 0
        assert c["data"]["train"] == [0, 40000] and c["data"]["train_more"] == [43000, 300000]
        if c["trainable"]["kind"] == "dictionary":
            assert c["trainable"]["input_bias"] == "mean" and c["trainable"]["bias_init"] == "mean" and c["trainable"]["skip"]
            batch = c["trainable"]["activation"]["kind"] == "batchtopk"
            assert (c["eval"].get("matched") is not None) == batch   # one threshold is scaled to exactly K; TopK keeps K
    assert configs["lw06-tc-topk-ctr-lr0.0002-w16384-L12-c297k-K64-s42"]["optim"]["lr"] == 2e-4
    assert configs["lw06-tc-topk-ctr-w16384-L12-c297k-K64-s42"]["optim"]["lr"] == 5e-4
    assert "lw06-cutoff-c297k-K64-s42" not in configs
