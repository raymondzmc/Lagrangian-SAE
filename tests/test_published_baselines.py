"""The published baselines of the plan of 13 Dec 2026 (plans/2026-12-13-published-baselines.md): M1 (top-k with every
weight trained), M2 (the rank-1 term), M3 (the percentile-band mask), R1 (released cross-layer transcoders), and the
configs their runs are made from."""

import copy
import json

import numpy as np
import pytest
import torch
import yaml

from lsae.config import NeuronMaskSection, RunConfig
from lsae.data.fused import forward
from lsae.evaluation.mask import evaluate_mask, solve_layer_scales, solve_mask_scale
from lsae.experiments import behaviour as B
from lsae.experiments import improve, published as P
from lsae.run import execute, load_run
from lsae.trainables.mask import NeuronMask

from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled
from test_mask import tokens
from test_mask_run import mask_cfg

N_LAYERS, N_NEURONS = 2, 32
MODELS = (lambda: unsettled(tiny_model()), lambda: unsettled(tiny_gated_model()))   # the second runs through hooks, as Qwen3 does


def build(model, calibration=None, **section):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, **section})
    m = NeuronMask(section, model, first_position=1)
    m.prepare(calibration or [tokens(seed=0), tokens(seed=1)])
    return m


def kl(model, m, batch):
    clean = forward(model, batch).logits.log_softmax(-1)
    masked = m.masked_logits(batch)[0].log_softmax(-1)
    return float((clean.exp() * (clean - masked)).sum(-1)[:, 1:].mean())


TOPK = {"kind": "topk_layer", "k": [3, 5]}
ALL = {"kind": "topk_layer", "k": [N_NEURONS, N_NEURONS]}


# ------------------------------------------------------------------ M1: top-k with every weight trained


def distilled(model, mask=None):
    return build(model, mask={**(mask or TOPK), "score": "absolute"}, off_value="zero", train="weights")


@pytest.mark.parametrize("make_model", MODELS)
def test_m1_before_any_step_is_top_k_alone_with_dropped_neurons_at_zero(make_model):
    model = make_model()
    alone = build(model, mask={**TOPK, "score": "absolute"}, off_value="zero")
    m = distilled(model)
    batch = tokens(seed=3)
    assert torch.equal(m.masked_logits(batch)[0], alone.masked_logits(batch)[0])
    assert torch.equal(m.kept(batch), alone.kept(batch))


@pytest.mark.parametrize("make_model", MODELS)
def test_m1_trains_its_own_copy_of_every_weight_and_leaves_the_teacher_as_it_was(make_model):
    model = make_model()
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    m = distilled(model)
    trained = dict(m.named_parameters())
    assert set(trained) == {f"student.{name}" for name in before} and all(p.requires_grad for p in trained.values())
    assert not any(p.requires_grad for p in model.parameters())
    optimizer = torch.optim.Adam(m.param_groups(1e-3)[0]["params"], lr=1e-3)
    first = m.training_step(tokens(seed=2))
    first.task_loss.backward()
    assert all(p.grad is not None for p in trained.values())
    assert bool((m.student.blocks[0].mlp.W_in.grad != 0).any()) and bool((m.student.blocks[0].attn.W_Q.grad != 0).any())
    optimizer.step()
    m.after_optimizer_step()
    assert all(torch.equal(p, before[name]) for name, p in model.named_parameters())          # the teacher
    assert not torch.equal(m.student.blocks[0].mlp.W_out, model.blocks[0].mlp.W_out)         # the student moved
    assert m.training_step(tokens(seed=2)).task_loss.item() < first.task_loss.item()
    assert any(key.startswith("student.") for key in m.state_dict())


def test_m1_is_scored_against_the_teacher_not_against_its_own_trained_copy():
    model = unsettled(tiny_gated_model())
    m = distilled(model, ALL)                  # keeps every neuron: the student alone decides the KL
    rows = tiny_tokens(16, seed=5)
    assert evaluate_mask(model, m, rows, 8, True, "cpu")["kl"] == pytest.approx(0.0, abs=1e-6)
    with torch.no_grad():
        m.student.unembed.W_U.add_(0.3 * torch.randn(m.student.unembed.W_U.shape, generator=torch.Generator().manual_seed(0)))
    scored = evaluate_mask(model, m, rows, 8, True, "cpu")
    assert scored["kl"] > 1e-3 and scored["ce_clean"] == pytest.approx(evaluate_mask(model, distilled(model, ALL), rows, 8, True, "cpu")["ce_clean"])


def test_m1_takes_no_correction_and_a_band_mask_is_not_trained():
    base = {"kind": "neuron_mask", "calibration_batches": 2, "mask": TOPK}
    with pytest.raises(ValueError, match="takes no correction"):
        NeuronMaskSection.model_validate({**base, "train": "weights", "correction": "recon_skip"})
    with pytest.raises(ValueError, match="band mask is not trained"):
        NeuronMaskSection.model_validate({**base, "mask": {"kind": "band", "initial_active": 16.0}, "calibration_contexts": 16, "train": "weights"})
    with pytest.raises(ValueError, match="calibration_contexts"):
        NeuronMaskSection.model_validate({**base, "mask": {"kind": "band", "initial_active": 16.0}})


# ------------------------------------------------------------------ M2: the rank-1 term


def rank1(model, mask=None, form="recon_skip_rank1"):
    return build(model, mask=mask or TOPK, off_value="mean", correction=form, train="correction")


@pytest.mark.parametrize("make_model", MODELS)
def test_m2_before_any_step_is_top_k_with_the_trained_correction_at_its_start(make_model):
    model = make_model()
    m, base = rank1(model), rank1(model, form="recon_skip")
    batch = tokens(seed=3)
    assert torch.equal(m.masked_logits(batch)[0], base.masked_logits(batch)[0])
    assert m.training_step(batch).task_loss.item() == base.training_step(batch).task_loss.item()
    extra = set(m.state_dict()) - set(base.state_dict())
    assert extra == {"correction_rank1_in", "correction_rank1_out"}
    assert m.correction_rank1_in.shape == (N_LAYERS, 2, N_NEURONS) and m.correction_rank1_out.shape == (N_LAYERS, 2, 16)
    assert bool((m.correction_rank1_out == 0).all()) and float(m.correction_rank1_in.abs().max()) <= 1 / N_NEURONS ** 0.5


def test_m2_adds_for_each_sign_the_sum_of_p_over_the_kept_neurons_of_that_sign_times_q():
    model = unsettled(tiny_gated_model())
    m, base = rank1(model), rank1(model, form="recon_skip")
    generator = torch.Generator().manual_seed(4)
    with torch.no_grad():
        m.correction_rank1_in.copy_(torch.randn(m.correction_rank1_in.shape, generator=generator))
        m.correction_rank1_out.copy_(torch.randn(m.correction_rank1_out.shape, generator=generator))
    batch = tokens(seed=3)
    acts = m._clean_activations(batch)[:, :, 0]                  # layer 0 reads the unmodified model's activations
    keep = m.kept(batch)[:, :, 0]
    assert torch.equal(keep, base.kept(batch)[:, :, 0]) and keep.sum(-1).eq(3).all()
    p, q = m.correction_rank1_in[0], m.correction_rank1_out[0]
    by_hand = torch.zeros(*batch.shape, 16)
    for c in range(batch.shape[0]):
        for t in range(batch.shape[1]):
            for i in keep[c, t].nonzero().flatten().tolist():
                side = 0 if acts[c, t, i] > 0 else 1
                by_hand[c, t] += p[side, i] * q[side]
    written = {}

    def mlp_out_of(mask):
        def keep_layer0(layer, mlp_in, out):
            new = mask._correct(layer, mlp_in, out)
            written.setdefault(id(mask), new) if layer == 0 else None
            return new
        forward(model, batch, mlp_post=lambda layer, a: mask._mask_layer(layer, a, None, training=False)[0], mlp_out=keep_layer0)
        return written[id(mask)]

    assert torch.allclose(mlp_out_of(m) - mlp_out_of(base), by_hand, atol=1e-5)


def test_m2_with_both_factors_at_zero_would_never_train_and_with_its_start_it_does():
    model = unsettled(tiny_gated_model())
    m = rank1(model)
    batch = tokens(seed=2)
    with torch.no_grad():
        kept_start = m.correction_rank1_in.detach().clone()
        m.correction_rank1_in.zero_()
    m.training_step(batch).task_loss.backward()
    assert not bool(m.correction_rank1_in.grad.any()) and not bool(m.correction_rank1_out.grad.any())   # the dead start
    m.zero_grad()
    with torch.no_grad():
        m.correction_rank1_in.copy_(kept_start)
    m.training_step(batch).task_loss.backward()
    assert bool((m.correction_rank1_out.grad != 0).any())            # q moves from the first step
    assert not bool(m.correction_rank1_in.grad.any())                # p waits for q, one step
    torch.optim.Adam(m.parameters(), lr=1e-2).step()
    m.zero_grad()
    m.training_step(batch).task_loss.backward()
    assert bool((m.correction_rank1_in.grad != 0).any())
    assert m.correction_weight.grad is not None and m.correction_recon.grad is not None


def test_m2s_start_is_drawn_from_the_runs_seed_and_survives_a_checkpoint(tmp_path):
    cfg = mask_cfg(tmp_path, name="rank1", train_contexts=80, terms=[], mask={"kind": "topk_layer", "k": [3, 5]})
    d = cfg.to_dict()
    d["trainable"].update({"off_value": "mean", "correction": "recon_skip_rank1", "train": "correction"})
    d["optim"]["lr"] = 1e-3
    cfg = RunConfig.model_validate(d)
    model = unsettled(tiny_model())
    final = execute(cfg, model=model)
    assert final["trained_parameters"] == 2 * (2 * 16 * 16 + 16) + 2 * 2 * (N_NEURONS + 16)   # R, S and the offset; p and q for two signs
    _, _, _, loaded = load_run(tmp_path / "runs" / "rank1", model)
    assert bool((loaded.correction_rank1_out != 0).any())
    again = copy.deepcopy(d)
    again["run"]["name"] = "rank1-again"
    execute(RunConfig.model_validate(again), model=model)
    _, _, _, second = load_run(tmp_path / "runs" / "rank1-again", model)
    assert torch.equal(second.correction_rank1_in, loaded.correction_rank1_in)      # one seed, one start, one run


# ------------------------------------------------------------------ M3: the percentile-band mask


def calibration(n=16):
    return [tokens(n // 2, seed=0), tokens(n // 2, seed=1)]


def banded(model, active=16.0, n=16, **more):
    return build(model, calibration=calibration(n), mask={"kind": "band", "initial_active": active}, calibration_contexts=n,
                 off_value="mean", **more)


@pytest.mark.parametrize("make_model", MODELS)
def test_m3_keeps_every_neuron_on_its_share_of_the_calibration_tokens_of_the_unmodified_model(make_model):
    model = make_model()
    m = banded(model, active=16.0)                    # 8 of 32 a layer: f = 0.25, and 176 tokens put 22 beyond each edge
    share = 8 / N_NEURONS
    both = torch.cat(calibration())
    clean = m._clean_activations(both)[:, 1:]
    for layer in range(N_LAYERS):
        out, count, keep = m._mask_layer(layer, clean[:, :, layer], None, training=False)
        rate = keep.float().mean((0, 1))
        assert float((rate / share - 1).abs().max()) <= 0.05                       # every neuron, within 5% of f
        assert float(count.mean()) == pytest.approx(8.0, rel=0.01)                 # the layer, within 1% of K
        below = clean[:, :, layer] < m.band_low[layer]
        above = clean[:, :, layer] > m.band_high[layer]
        assert torch.equal(keep, below | above)
        assert torch.allclose(below.float().mean((0, 1)), above.float().mean((0, 1)), atol=1e-6)   # symmetric in rank
        assert torch.allclose(out[keep], clean[:, :, layer][keep], rtol=0, atol=1e-6)   # kept: the activation itself (off + (a - off), as in every mask)
        assert torch.equal(out[~keep], m.baseline[layer].expand_as(out)[~keep])    # inside the band: the neuron's mean
        assert bool((m.band_low[layer] <= m.band_centre[layer]).all() and (m.band_centre[layer] <= m.band_high[layer]).all())
    assert m.band_check["values_beyond_each_edge"] == 22 and m.band_check["tokens"] == 176
    assert m.band_check["count"] == pytest.approx([8.0, 8.0], rel=0.01)
    assert torch.allclose(m.baseline, clean.mean((0, 1)), atol=1e-6)                # the mean over the same contexts


def test_m3_treats_a_value_on_a_band_edge_as_inside_the_band_at_every_scale():
    model = unsettled(tiny_gated_model())
    m = banded(model)
    low, high, centre = m.band_low[0], m.band_high[0], m.band_centre[0]
    for scale in (1.0, 0.5, 2.0):
        m.gate_scale = scale
        edge_low, edge_high = m._band_edges(0)
        assert torch.allclose(edge_low, centre - (centre - low) * scale) and torch.allclose(edge_high, centre + (high - centre) * scale)
        acts = torch.stack([edge_low, edge_high, torch.nextafter(edge_low, edge_low - 1), torch.nextafter(edge_high, edge_high + 1),
                            (edge_low + edge_high) / 2])
        out, count, keep = m._mask_layer(0, acts, None, training=False)
        assert not bool(keep[0].any()) and not bool(keep[1].any()) and not bool(keep[4].any())     # on an edge, or inside: ablated
        assert bool(keep[2].all()) and bool(keep[3].all())                                         # just outside: kept
        assert torch.equal(out[0], m.baseline[0]) and count.tolist() == [0.0, 0.0, 32.0, 32.0, 0.0]
    m.gate_scale = 1.0


def test_m3_is_fitted_on_the_unmodified_model_and_has_nothing_to_train():
    model = unsettled(tiny_gated_model())
    m = banded(model)
    assert list(m.parameters()) == []
    assert {"band_low", "band_high", "band_centre"} <= set(m.state_dict())
    both = torch.cat(calibration())
    acts = m._clean_activations(both)[:, 1:, 1].flatten(0, 1)          # layer 1 of the unmodified model, not of the masked one
    ordered = acts.sort(dim=0).values
    assert torch.allclose(m.band_low[1], (ordered[21] + ordered[22]) / 2)
    assert torch.allclose(m.band_high[1], (ordered[-23] + ordered[-22]) / 2)
    assert torch.allclose(m.band_centre[1], (ordered[87] + ordered[88]) / 2)
    with_correction = banded(model, correction="recon_skip", train="correction")
    assert {name for name, p in with_correction.named_parameters() if p.requires_grad} == {"correction_weight", "correction_bias", "correction_recon"}
    assert torch.equal(with_correction.masked_logits(tokens(seed=3))[0], m.masked_logits(tokens(seed=3))[0])


def test_m3_is_scored_with_every_layer_at_its_budget_or_with_the_total_at_the_budget():
    model = unsettled(tiny_gated_model())
    m = banded(model, active=16.0, n=64)
    rows = tiny_tokens(64, seed=7)
    layers = solve_layer_scales(model, m, rows, 8, 1, target=8.0, tolerance=0.01)
    assert m.layer_scale is None and len(layers["layer_scales"]) == N_LAYERS
    m.layer_scale = torch.tensor(layers["layer_scales"])
    per_layer = m.masked_logits(torch.from_numpy(rows.astype(np.int64)))[1][:, 1:].mean((0, 1))
    assert per_layer.tolist() == pytest.approx([8.0, 8.0], rel=0.011)
    assert layers["active_per_layer"] == pytest.approx(per_layer.tolist(), rel=1e-5)
    m.layer_scale = None
    common = solve_mask_scale(model, m, rows, 8, 1, target=16.0, tolerance=0.01)
    assert common["active"] == pytest.approx(16.0, rel=0.011) and m.gate_scale == 1.0
    wide = banded(model, active=16.0, n=64)
    wide.gate_scale = 2.0                              # wider bands keep fewer
    assert float(wide.masked_logits(tokens(seed=3))[1].mean()) < float(m.masked_logits(tokens(seed=3))[1].mean())
    with pytest.raises(ValueError, match="band mask"):
        solve_layer_scales(model, build(model, mask=TOPK), rows, 8, 1, target=4.0)


def band_run(tmp_path, name, trained):
    cfg = mask_cfg(tmp_path, name=name, train_contexts=160 if trained else 0, terms=[], mask={"kind": "topk_layer", "k": [8, 8]})
    d = cfg.to_dict()
    d["trainable"].update({"mask": {"kind": "band", "initial_active": 16.0}, "off_value": "mean", "calibration_contexts": 20,
                           "calibration_batches": 3})
    if trained:
        d["trainable"].update({"correction": "recon_skip", "train": "correction"})
        d["log"]["validate_at"] = [1.0]
    d["optim"]["lr"] = 1e-3
    d["data"]["val"], d["data"]["test"] = [2000, 2016], [2016, 2024]
    d["eval"] = {"split": "test", "contexts": 8, "batch_contexts": 8, "spliced_loss": False,
                 "matched": {"target_l0": 16.0, "split": "val", "contexts": 16, "tolerance": 0.02}}
    return RunConfig.model_validate(d)


@pytest.mark.parametrize("trained", (False, True))
def test_m3_runs_through_the_loop_on_500_style_calibration_contexts_and_writes_both_scorings(tmp_path, trained):
    model = unsettled(tiny_gated_model())
    final = execute(band_run(tmp_path, "band", trained), model=model)
    assert final["band_calibration"]["tokens"] == 20 * 11              # 2 batches of 8 and one of 4: 20 contexts, not 16 or 24
    assert final["steps"] == (20 if trained else 0)
    assert final["trained_parameters"] == (2 * (2 * 16 * 16 + 16) if trained else 0)
    matched = final["eval_matched"]
    assert len(matched["layer_scales"]) == N_LAYERS and matched["gate_scale"] == 1.0
    assert matched["solved_on"]["active_per_layer"] == pytest.approx([8.0, 8.0], rel=0.021)
    assert matched["solved_on"]["each_layer_at"] == 8.0
    assert matched["common_scale"]["solved_on"]["active"] == pytest.approx(16.0, rel=0.021)
    assert {"kl", "ce_delta", "top1_agreement", "active", "gate_scale"} <= set(matched["common_scale"])
    assert final["eval"]["kl"] > 0 and "layer_scales" not in final["eval"]          # before any rescaling
    cfg, _, _, loaded = load_run(tmp_path / "runs" / "band", model)
    assert loaded.layer_scale is None and bool(loaded.prepared)
    assert P.test_kl(final) == matched["kl"] and P.test_kl(final, common=True) == matched["common_scale"]["kl"]


# ------------------------------------------------------------------ every arm with every neuron kept


@pytest.mark.parametrize("make_model", MODELS)
def test_every_arm_that_keeps_every_neuron_is_the_unmodified_model(make_model):
    model = make_model()
    batch = tokens(seed=3)
    everything = float(N_LAYERS * N_NEURONS)
    arms = {"M1": distilled(model, ALL),
            "M2": rank1(model, ALL),
            "M3 as published": banded(model, active=everything),
            "M3 with the correction": banded(model, active=everything, correction="recon_skip", train="correction")}
    for name, m in arms.items():
        assert kl(model, m, batch) == pytest.approx(0.0, abs=1e-6), name
        assert float(m.masked_logits(batch)[1].sum(-1).mean()) == everything, name
        scored = evaluate_mask(model, m, tiny_tokens(16, seed=5), 8, True, "cpu")
        assert scored["kl"] == pytest.approx(0.0, abs=1e-6) and scored["top1_agreement"] == 1.0, name


# ------------------------------------------------------------------ R1: released cross-layer transcoders


def toy_clt(model, features=24, seed=0, threshold=0.05):
    g = torch.Generator().manual_seed(seed)
    n, d = model.cfg.n_layers, model.cfg.d_model
    return [{"W_enc": torch.randn(features, d, generator=g) / d ** 0.5, "b_enc": 0.1 * torch.randn(features, generator=g),
             "b_dec": 0.1 * torch.randn(d, generator=g), "W_dec": torch.randn(features, n - layer, d, generator=g) / features ** 0.5,
             "threshold": None if threshold is None else torch.full((features,), threshold)} for layer in range(n)]


def ungated():
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    cfg = HookedTransformerConfig(n_layers=3, d_model=16, n_ctx=12, d_head=4, n_heads=4, d_vocab=50, d_mlp=32, act_fn="silu", gated_mlp=True,
                                  normalization_type="RMS", positional_embedding_type="rotary", seed=0, device="cpu")
    model = HookedTransformer(cfg)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return unsettled(model)


def test_r1_with_the_error_term_on_is_the_checkpoint_itself():
    model = ungated()
    arm = B.CrossLayerTranscoders(model, toy_clt(model))
    batch = tokens(seed=3)
    clean = forward(model, batch).logits.log_softmax(-1)
    with_error = arm.run(batch, error=True)[0].log_softmax(-1)
    assert float((clean.exp() * (clean - with_error)).sum(-1).mean()) == pytest.approx(0.0, abs=1e-6)
    assert torch.allclose(with_error, clean, atol=1e-4)
    without = arm.run(batch)[0].log_softmax(-1)
    assert float((clean.exp() * (clean - without)).sum(-1).mean()) > 1e-3      # a random transcoder is not the model


@pytest.mark.parametrize("threshold", (0.05, None))
def test_r1_writes_at_each_layer_the_sum_of_every_earlier_layers_features_through_their_decoders(threshold):
    model = ungated()
    weights = toy_clt(model, threshold=threshold)
    arm = B.CrossLayerTranscoders(model, weights)
    arm.chunk = 7                                                   # chunks that do not divide the batch
    batch = tokens(seed=3)
    cap, recon, counts = arm.clean_reconstruction(batch)
    feats = []
    for layer in range(3):
        x = cap[layer, "ln2_normalized"] * model.blocks[layer].ln2.w
        pre = x @ weights[layer]["W_enc"].T + weights[layer]["b_enc"]
        feats.append(pre * (pre > threshold) if threshold is not None else torch.relu(pre))
        assert torch.equal(counts[:, :, layer], (feats[-1] != 0).sum(-1))
    for out_layer in range(3):
        by_hand = sum(feats[l] @ weights[l]["W_dec"][:, out_layer - l] for l in range(out_layer + 1)) + weights[out_layer]["b_dec"]
        assert torch.allclose(recon[:, :, out_layer], by_hand, atol=1e-5)
    # the replaced model: layer 0 reads the unmodified input, so it writes the clean reconstruction; later layers do not
    seen = {}
    logits, count = arm.run(batch)
    assert count.shape == batch.shape and float(arm.layer_tokens) == batch.shape[0] * (batch.shape[1] - 1)
    stats = arm.on_clean_inputs(batch, first=1)
    assert len(stats["sse"]) == 3 and stats["tokens"] == batch.shape[0] * (batch.shape[1] - 1)
    target = cap[0, "mlp_out"][:, 1:]
    assert stats["sse"][0] == pytest.approx(float((recon[:, 1:, 0] - target).pow(2).sum()), rel=1e-5)
    assert stats["spread"][0] == pytest.approx(float((target - target.mean((0, 1))).pow(2).sum()), rel=1e-5)


def test_r1_refuses_a_file_it_does_not_read(tmp_path, monkeypatch):
    from safetensors.torch import save_file

    def fake_download(repo, name):
        return str(tmp_path / name)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", fake_download)
    for layer in range(2):
        save_file({f"W_enc_{layer}": torch.zeros(4, 3), f"b_enc_{layer}": torch.zeros(4), f"b_dec_{layer}": torch.zeros(3),
                   f"threshold_{layer}": torch.ones(4)}, str(tmp_path / f"W_enc_{layer}.safetensors"))
        save_file({f"W_dec_{layer}": torch.zeros(4, 2 - layer, 3)}, str(tmp_path / f"W_dec_{layer}.safetensors"))
    weights = B.load_cross_layer_transcoders("x/y", 2, "cpu", dtype=torch.float32)
    assert [w["W_dec"].shape[1] for w in weights] == [2, 1] and weights[0]["threshold"].shape == (4,)
    save_file({"W_enc_0": torch.zeros(4, 3), "b_enc_0": torch.zeros(4), "b_dec_0": torch.zeros(3), "W_skip_0": torch.zeros(3, 3)},
              str(tmp_path / "W_enc_0.safetensors"))
    with pytest.raises(ValueError, match="skip connection"):
        B.load_cross_layer_transcoders("x/y", 2, "cpu", dtype=torch.float32)


# ------------------------------------------------------------------ the configs


def changed(a: dict, b: dict, path="") -> set:
    keys = set(a) | set(b)
    out = set()
    for key in keys:
        if isinstance(a.get(key), dict) and isinstance(b.get(key), dict):
            out |= changed(a[key], b[key], f"{path}{key}.")
        elif a.get(key) != b.get(key):
            out.add(f"{path}{key}")
    return out


def test_the_tuned_arm_is_built_exactly_as_its_reported_runs_were():
    for count, seed, folder in ((64, 42, "improve-b4"), (64, 0, "improve-ref"), (32, 1, "improve-r7"), (256, 42, "improve-ref")):
        config = P.tuned(count, seed)
        assert config == yaml.safe_load(open(f"configs/{folder}/{config['run']['name']}.yaml"))


def test_top_k_alone_with_its_checkpoint_kept_is_the_reported_runs_config_under_another_name():
    for count, k in ((64, 1792), (128, 3584)):
        assert P.alone(count, arm="topk-alone") == yaml.safe_load(open(f"configs/improve-e/il06-topk-alone-K{k}-s42.yaml"))
    again = P.alone(64)
    assert changed(again, P.alone(64, arm="topk-alone")) == {"run.name", "run.arm"} and again["run"]["name"] == "il06-topk-alone-ck-K1792-s42"
    assert [c["run"]["name"] for c in P.alone_configs()] == [f"il06-topk-alone-ck-K{k}-s42" for k in (896, 1792, 3584, 7168)]
    assert all(c["optim"]["train_contexts"] == 0 for c in P.alone_configs())


def test_the_home_regime_check_is_the_band_mask_as_published_at_the_reports_own_bands():
    configs = P.home_configs()
    assert [c["run"]["name"] for c in configs] == [f"il06-band-alone-home-{b}-s42" for b in ("p25-p75", "p10-p90", "p5-p95")]
    for config, share in zip(configs, (0.5, 0.2, 0.1)):
        RunConfig.model_validate(config)
        assert config["trainable"]["mask"]["initial_active"] == pytest.approx(share * 3072 * 28)
        assert changed(config, P.band(64, 42, corrected=False)) == {"run.name", "run.arm", "trainable.mask.initial_active", "eval.matched.target_l0"}


def test_each_baseline_differs_from_the_tuned_arm_only_in_what_its_arm_changes():
    for count in P.COUNTS:
        for seed in P.SEEDS:
            tuned = P.tuned(count, seed)
            assert changed(P.rank1(count, seed), tuned) == {"run.name", "run.arm", "trainable.correction"}
            assert changed(P.band(count, seed, corrected=True), tuned) == {
                "run.name", "run.arm", "trainable.mask.kind", "trainable.mask.k", "trainable.mask.initial_active",
                "trainable.calibration_contexts", "trainable.calibration_batches"}
            assert changed(P.distilled(count, seed), tuned) == {
                "run.name", "run.arm", "trainable.off_value", "trainable.mask.score", "trainable.correction", "trainable.train",
                "optim.lr", "optim.warmup_steps", "optim.min_lr_factor", "optim.max_grad_norm", "optim.fused",
                "log.probe.lean", "log.snapshot_at"}
    alone = P.band(64, 42, corrected=False)
    assert changed(alone, P.band(64, 42, corrected=True)) == {"run.name", "run.arm", "trainable.correction", "trainable.train",
                                                              "optim.train_contexts", "log.validate_at", "log.snapshot_at"}
    assert alone["optim"]["train_contexts"] == 0 and alone["data"]["train_more"] == [43000, 300000]    # the same pool, so the same 500 contexts


def test_the_baselines_settings_are_the_briefs():
    m1 = P.distilled(64, 42)
    assert m1["trainable"] == {"kind": "neuron_mask", "calibration_batches": 16, "off_value": "zero", "train": "weights",
                               "mask": {"kind": "topk_layer", "k": [64] * 28, "score": "absolute"}}
    assert (m1["optim"]["lr"], m1["optim"]["warmup_steps"], m1["optim"]["min_lr_factor"], m1["optim"]["max_grad_norm"]) == (1e-5, 200, 1.0, 1.0)
    assert m1["optim"]["schedule"] == "cosine" and m1["optim"]["train_contexts"] == 40000 and m1["data"]["batch_contexts"] == 8
    from lsae.training.loop import lr_factor
    assert [lr_factor(s, 5000, 200, 1.0) for s in (0, 99, 199, 200, 2500, 4999)] == [1 / 200, 0.5, 1.0, 1.0, 1.0, 1.0]   # warm-up, then constant
    m3 = P.band(32, 42, corrected=True)
    assert m3["trainable"]["mask"] == {"kind": "band", "initial_active": 896.0} and m3["trainable"]["calibration_contexts"] == 500
    assert m3["trainable"]["off_value"] == "mean" and m3["optim"]["lr"] == 1e-4 and m3["trainable"]["correction"] == "recon_skip"
    assert P.rank1(256, 1)["optim"] == P.tuned(256, 1)["optim"]
    for config in P.stage_a() + P.stage_b() + P.stage_c() + P.stage_d() + P.stage_e(True, True) + P.checks():
        RunConfig.model_validate(config)
        assert config["model"]["name"] == "Qwen/Qwen3-0.6B"                       # nothing larger under this plan
        assert config["eval"]["matched"]["target_l0"] in (896.0, 1792.0, 3584.0, 7168.0)


def test_the_stages_hold_the_runs_the_brief_lists():
    names = lambda configs: [c["run"]["name"] for c in configs]      # noqa: E731
    assert len(P.stage_a()) == 4 and all("band-alone" in n and n.endswith("-s42") for n in names(P.stage_a()))
    assert len(P.stage_b()) == 12 and len(set(names(P.stage_b()))) == 12
    c = names(P.stage_c())
    assert len(c) == 8 and sum("K1792" in n or "K3584" in n for n in c) == 6 and sum(n.endswith("-s42") for n in c) == 4
    assert len(P.stage_d()) == 4 and all(n.endswith("-s42") for n in names(P.stage_d()))
    assert P.stage_e(False, False) == [] and len(P.stage_e(True, False)) == 4 and len(P.stage_e(False, True)) == 8
    both = names(P.stage_e(True, True))
    everything = names(P.stage_a()) + names(P.stage_b()) + c + names(P.stage_d()) + both
    assert len(set(everything)) == len(everything) == 40
    assert not any(n.endswith("-s42") for n in both)
    existing = {p.stem for p in __import__("pathlib").Path("configs").glob("improve*/*.yaml")}
    assert not set(everything) & existing                             # no new run shares a name with a reported one


def test_close_is_within_a_quarter_of_the_method_at_64_or_128_on_seed_42(tmp_path):
    def put(arm, count, kl_, common=None):
        folder = tmp_path / P.name(arm, count, 42)
        folder.mkdir(parents=True)
        matched = {"kl": kl_} if common is None else {"kl": kl_, "common_scale": {"kl": common}}
        (folder / "final.json").write_text(json.dumps({"eval_matched": matched}))

    put("method", 64, 0.36), put("method", 128, 0.28)
    put("distilled", 64, 0.60), put("distilled", 128, 0.36)
    assert not P.close(tmp_path, "distilled")["close"]                 # 67% and 29% above
    put("band_corrected", 64, 0.47, common=0.449), put("band_corrected", 128, 0.40, common=0.39)
    verdict = P.close(tmp_path, "band_corrected")
    assert verdict["close"] and verdict["cells"][64]["above_method"] == pytest.approx(0.449 / 0.36 - 1)   # either scoring counts
    with pytest.raises(FileNotFoundError):
        P.close(tmp_path, "rank1")
    put("rank1", 64, 0.44)                                              # inside the line at 64: settled before 128 is in
    assert P.close(tmp_path, "rank1")["close"] and P.close(tmp_path, "rank1")["missing"] == [128]
    (tmp_path / P.name("distilled", 128, 42) / "final.json").unlink()   # outside at 64 and 128 not in: not settled
    with pytest.raises(FileNotFoundError):
        P.close(tmp_path, "distilled")


def test_diverged_is_200_updates_in_a_row_above_the_first_after_warm_up():
    def rows(values):
        return [{"step": i, "kl": v} for i, v in enumerate(values)]

    assert not P.diverged(rows([5.0] + [6.0] * 199 + [4.0] * 400))            # above only during warm-up
    assert not P.diverged(rows([5.0] + [4.0] * 199 + [6.0] * 199 + [4.0] * 10))   # 199 in a row
    assert P.diverged(rows([5.0] + [4.0] * 199 + [6.0] * 200))
    assert not P.diverged(rows([5.0] + [4.0] * 199 + ([6.0] * 150 + [4.9]) * 5))  # never 200 in a row
    assert not P.diverged([])


# ------------------------------------------------------------------ the probe, the digest and the health numbers on the new arms


def probed_arm(tmp_path, name, arm, train_contexts=1600):
    from test_probe import probed

    d = probed(tmp_path, name, mask={"kind": "topk_layer", "k": [4, 4]}, terms=[], train_contexts=train_contexts).to_dict()
    d["log"]["validate_at"] = [0.9, 1.0] if train_contexts else []
    if arm == "rank1":
        d["trainable"].update({"off_value": "mean", "correction": "recon_skip_rank1", "train": "correction"})
        d["optim"]["lr"] = 1e-3
    elif arm == "distilled":
        d["trainable"].update({"off_value": "zero", "train": "weights"})
        d["trainable"]["mask"]["score"] = "absolute"
        d["optim"].update({"lr": 1e-3, "min_lr_factor": 1.0, "max_grad_norm": 1.0})
        d["log"]["probe"]["lean"] = True
    else:
        d["trainable"].update({"mask": {"kind": "band", "initial_active": 8.0}, "off_value": "mean", "calibration_contexts": 20})
        if arm == "band_corrected":
            d["trainable"].update({"correction": "recon_skip", "train": "correction"})
            d["optim"]["lr"] = 1e-3
    return RunConfig.model_validate(d)


@pytest.mark.parametrize("arm", ("rank1", "distilled", "band", "band_corrected"))
def test_each_new_arm_runs_with_the_probe_and_its_digest_passes_its_own_check(tmp_path, arm):
    from lsae.ops import digest as D

    model = unsettled(tiny_gated_model())
    steps = 0 if arm == "band" else 200
    final = execute(probed_arm(tmp_path, arm, arm, train_contexts=8 * steps), model=model)
    folder = tmp_path / "runs" / arm
    text = D.build(folder)
    D.check(folder, text)
    assert [line[3] for line in text.splitlines() if line.startswith("## ")] == list("abcdefgh")
    assert final["steps"] == steps and "validation_at_k" in final
    if steps:
        health = P.health(tmp_path / "runs", arm)
        assert health["probe_step_end"] == steps and health["probe_kl_end"] < health["probe_kl_start"] and not health["failed"]
        assert health["validation_kl_end"] == final["validation"][-1]["kl"]
        assert "train_kl_change_over_last_tenth" in health
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        assert not P.diverged(rows, warmup=10, run=50)


def test_the_probe_of_a_run_that_trains_the_weights_measures_the_trained_copy(tmp_path):
    import pandas as pd

    model = unsettled(tiny_gated_model())
    final = execute(probed_arm(tmp_path, "m1", "distilled"), model=model)
    t = pd.read_parquet(tmp_path / "runs" / "m1" / "metrics.parquet")
    kl_ = t[(t.metric == "validation_kl") & (t.layer == -1)].sort_values("step")
    assert kl_.value.iloc[-1] < 0.9 * kl_.value.iloc[0]                       # the student, which improved; the teacher did not move
    assert "single_layer_kl" not in set(t.metric)                              # not measured where every weight moved
    _, _, _, loaded = load_run(tmp_path / "runs" / "m1", model)
    rows = tiny_tokens(2024)[2000:2008]
    assert evaluate_mask(model, loaded, rows, 8, True, "cpu")["kl"] == pytest.approx(float(kl_.value.iloc[-1]), rel=1e-4)
    assert final["trained_parameters"] == sum(p.numel() for p in model.parameters())


# ------------------------------------------------------------------ the larger models


def test_the_placement_free_clipping_is_pytorchs_clipping_up_to_rounding():
    from lsae.training.loop import clip_gradients

    torch.manual_seed(0)
    a = [torch.nn.Parameter(torch.randn(7, 5)), torch.nn.Parameter(torch.randn(11)), torch.nn.Parameter(torch.randn(3, 2))]
    b = [torch.nn.Parameter(p.detach().clone()) for p in a]
    for p, q in zip(a, b):
        p.grad = torch.randn(p.shape) * 3
        q.grad = p.grad.clone()
    b[2].grad = None                                   # a parameter with no gradient is left out by both
    a[2].grad = None
    ours, theirs = clip_gradients(a, 1.0), torch.nn.utils.clip_grad_norm_(b, 1.0)
    assert float(ours) == pytest.approx(float(theirs), rel=1e-6)
    assert all(torch.allclose(p.grad, q.grad, rtol=1e-5) for p, q in zip(a[:2], b[:2]))
    assert float(torch.stack([p.grad.pow(2).sum() for p in a[:2]]).sum().sqrt()) == pytest.approx(1.0, rel=1e-4)
    small = [torch.nn.Parameter(torch.zeros(4))]
    small[0].grad = torch.full((4,), 0.01)
    clip_gradients(small, 1.0)
    assert torch.equal(small[0].grad, torch.full((4,), 0.01))      # under the limit: untouched


def test_the_larger_models_arms_are_built_from_their_own_tuned_runs():
    for test, layers in (("il17", 28), ("il8", 36)):
        runs = P.model_configs(test)
        assert {arm: len(c) for arm, c in runs.items()} == {"band": 4, "alone": 4, "band_corrected": 4, "rank1": 12, "distilled": 12}
        names_ = [c["run"]["name"] for configs in runs.values() for c in configs]
        assert len(set(names_)) == 36 and all(n.startswith(test + "-") for n in names_)
        for configs in runs.values():
            for config in configs:
                RunConfig.model_validate(config)
        for count in P.COUNTS:
            tuned = P.tuned(count, 42, test)
            assert tuned["run"]["name"] == P.name("tuned", count, 42, test) and len(tuned["trainable"]["mask"]["k"]) == layers
            assert changed(P.rank1(count, 42, test), tuned) == {"run.name", "run.arm", "trainable.correction"}
            m1 = P.distilled(count, 42, test=test)
            assert m1["optim"]["clip"] == "placement_free" and m1["optim"]["lr"] == 1e-5 and m1["optim"]["max_grad_norm"] == 1.0
            assert m1["trainable"].get("student_devices", 1) == (4 if test == "il8" else 1)
            assert m1["optim"]["train_contexts"] == tuned["optim"]["train_contexts"] == 20000
    assert P.tuned(64, 42, "il8")["model"]["dtype"] == "bfloat16" and P.tuned(64, 42, "il8")["optim"]["max_grad_norm"] == 10.0
    assert "clip" not in P.distilled(64, 42)["optim"]                      # Qwen3-0.6B's runs are as they ran
    # Qwen3-14B (15 Dec, after M1 was set aside): the same arms without M1, on the stable recipe at 2e-5
    runs = P.model_configs("il14")
    assert {arm: len(c) for arm, c in runs.items()} == {"band": 4, "alone": 4, "band_corrected": 4, "rank1": 12}
    for configs in runs.values():
        for config in configs:
            RunConfig.model_validate(config)
            assert config["model"] == {"name": "Qwen/Qwen3-14B", "dtype": "bfloat16"}
    for count in P.COUNTS:
        tuned = P.tuned(count, 42, "il14")
        assert tuned["run"]["name"] == f"il14-topk-rcorr-fresh-b1-lr2e-05-clip10-K{40 * count}-s42" and len(tuned["trainable"]["mask"]["k"]) == 40
        assert P.name("method", count, 42, "il14") == f"il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K{40 * count}-s42"
        assert changed(P.rank1(count, 42, "il14"), tuned) == {"run.name", "run.arm", "trainable.correction"}
    assert [c["run"]["arm"].split("-")[0] for c in P.model_checks("il14")] == ["topk", "band", "band"]
    one, four = P.spread_check()
    assert changed(one, four) == {"run.name", "trainable.student_devices"}


def test_a_collapse_is_a_run_that_ends_well_above_its_own_best_stretch():
    rows = lambda values: [{"step": i, "kl": v} for i, v in enumerate(values)]      # noqa: E731
    fine = P.collapsed(rows([5.0] * 10 + [0.5] * 1990))
    assert not fine["collapsed"] and fine["ratio"] == pytest.approx(1.0)
    gone = P.collapsed(rows([5.0] * 10 + [0.5] * 1240 + [3.0] * 750))
    assert gone["collapsed"] and gone["best"] == pytest.approx(0.5) and gone["last"] == pytest.approx(3.0)
    assert not P.diverged(rows([5.0] * 10 + [0.5] * 1240 + [3.0] * 750))             # the brief's own test does not see it
    assert not P.collapsed(rows([5.0] * 10 + [0.5] * 1740 + [0.59] * 250))["collapsed"]   # 18% up: under the line
    assert not P.collapsed(rows([1.0] * 100))["collapsed"]
    again = P.fallback(128, 42, "il17")
    assert again["optim"]["lr"] == 3e-6 and again["run"]["name"] == "il17-topk-distil-fresh-b1-lr3e-06-K3584-s42"
    assert changed(again, P.distilled(128, 42, test="il17")) == {"run.name", "run.arm", "optim.lr"}


def test_the_rate_check_is_the_three_main_arms_of_qwen3_8b_at_a_third_and_three_times_their_rate():
    grid = P.rate_check()
    rates = sorted(c["trainable"].get("correction_lr") or c["optim"]["lr"] for c in grid)       # the method's is its correction's
    assert rates == [1e-5] * 3 + [1e-4] * 3 and len({c["run"]["name"] for c in grid}) == 6
    for c in grid:
        RunConfig.model_validate(c)


def test_the_rate_check_keeps_a_rate_unless_another_is_lower_by_more_than_the_noise_line(tmp_path):
    import importlib.util
    import subprocess
    import sys
    spec = importlib.util.spec_from_file_location("rate_check", "scripts/rate_check.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    assert rc.decide({1e-5: 0.80, 3e-5: 0.70, 1e-4: 0.695}) == 3e-5          # 0.7% lower: inside the line
    assert rc.decide({1e-5: 0.80, 3e-5: 0.70, 1e-4: 0.68}) == 1e-4           # 2.9% lower: the arm moves
    assert rc.candidates("method", 3e-5)[1] == "il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s42"
    assert {n for arm in rc.KEYS for rate in (1e-5, 1e-4) for n in rc.candidates(arm, rate)} == {c["run"]["name"] for c in P.rate_check()}

    def put(name, value):
        (tmp_path / name).mkdir(parents=True, exist_ok=True)
        (tmp_path / name / "final.json").write_text(json.dumps({"validation_at_k": {"kl": value}}))

    def run(*more):
        return subprocess.run([sys.executable, "scripts/rate_check.py", "--runs", str(tmp_path), *more], capture_output=True, text=True)

    assert run().returncode == 2 and "incomplete" in run().stdout              # nothing run yet
    for arm in rc.KEYS:
        for rate, value in ((1e-5, 0.80), (3e-5, 0.70), (1e-4, 0.71)):
            put(rc.candidates(arm, rate)[-1], value)
    assert run().returncode == 0 and run().stdout.count("keeps 3e-05") == 3
    put(rc.candidates("tuned", 1e-4)[0], 0.60)
    out = run("--emit", str(tmp_path / "owed"))
    assert out.returncode == 3 and "MOVES to 0.0001" in out.stdout and len(list((tmp_path / "owed").glob("il8-topk-rcorr-*.yaml"))) == 12
