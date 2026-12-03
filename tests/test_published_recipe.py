"""The recipe of Shabalin and Piotrowski (arXiv 2610.24521, appendix A.1) as re-implemented for the fixed-KL task of
3 Dec: top-k by |activation| with dropped neurons at zero, per-layer FVU plus a KL matched to it in size, Muon."""

import pytest
import torch

from lsae.config import NeuronMaskSection
from lsae.data.fused import forward
from lsae.trainables.mask import NeuronMask
from lsae.training import muon

from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled


def tokens(n=8, seed=0):
    return torch.from_numpy(tiny_tokens(n, seed=seed)).long()


def published(model, correction="recon_skip", loss="fvu_plus_matched_kl"):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": {"kind": "topk_layer", "k": [3, 5]},
                                                "calibration_batches": 2, "correction": correction, "train": "correction",
                                                "off_value": "zero", "loss": loss})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


@pytest.mark.parametrize("make", [tiny_model, tiny_gated_model])
def test_the_reconstruction_term_is_each_layers_fvu_on_the_unmodified_input_averaged(make):
    model = unsettled(make())
    m = published(model)
    with torch.no_grad():
        m.correction_weight.normal_(0, 0.05)
        m.correction_bias.normal_(0, 0.05)
    t = tokens(seed=3)
    points = {(layer, p) for layer in range(2) for p in ("mlp_post", "ln2_normalized", "mlp_out")}
    cap = forward(model, t, capture=points).captured
    expected = []
    for layer, k in enumerate((3, 5)):
        acts = cap[layer, "mlp_post"]
        keep = torch.zeros_like(acts, dtype=torch.bool).scatter_(-1, acts.abs().topk(k, dim=-1).indices, True)
        mlp = model.blocks[layer].mlp
        y = (acts * keep) @ mlp.W_out + mlp.b_out
        y = y @ m.correction_recon[layer] + cap[layer, "ln2_normalized"] @ m.correction_weight[layer] + m.correction_bias[layer]
        target = cap[layer, "mlp_out"][:, 1:]
        expected.append(float((y[:, 1:] - target).pow(2).sum() / (target - target.mean((0, 1))).pow(2).sum()))
    out = m.training_step(t)
    assert out.metrics["fvu"] == pytest.approx(sum(expected) / 2, rel=1e-4)


def test_the_kl_is_weighted_to_the_size_of_the_reconstruction_term_and_both_reach_the_correction():
    model = unsettled(tiny_model())
    m = published(model)
    out = m.training_step(tokens(seed=2))
    assert out.metrics["kl_weight"] == pytest.approx(out.metrics["fvu"] / out.metrics["kl"], rel=1e-5)
    assert out.task_loss.item() == pytest.approx(2 * out.metrics["fvu"], rel=1e-5)
    out.task_loss.backward()
    assert bool((m.correction_recon.grad != 0).any()) and bool((m.correction_weight.grad != 0).any())
    plain = published(model, loss="kl")
    assert "fvu" not in plain.training_step(tokens(seed=2)).metrics


def test_dropped_neurons_are_zero_and_the_ranking_is_by_the_activation_itself():
    model = unsettled(tiny_gated_model())
    m = published(model, correction="recon")
    t = tokens(seed=4)
    acts = forward(model, t, capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    kept = m.kept(t)[:, :, 0]
    assert torch.equal(kept, torch.zeros_like(kept).scatter_(-1, acts.abs().topk(3, dim=-1).indices, True))
    assert float(m.baseline.abs().sum()) == 0.0
    assert not hasattr(m, "correction_weight")


def test_muon_orthogonalises_each_matrix_of_a_stack():
    g = torch.randn(3, 16, 16)
    u = muon.orthogonalise(g).float()
    s = torch.linalg.svdvals(u)
    assert s.min() > 0.5 and s.max() < 1.3       # the quintic's approximate fixed band, not exactly 1
    assert not torch.allclose(u[0], u[1])


def test_muon_takes_matrices_and_adam_vectors_and_the_loss_falls():
    model = unsettled(tiny_model())
    m = published(model)
    groups = m.param_groups(1e-3)
    opt = muon.build(groups, (0.9, 0.999), 1e-8, matrix_ndim=3)
    kinds = [type(o).__name__ for o in opt.optimizers]
    assert kinds == ["Muon", "Adam"]
    assert {id(p) for p in opt.optimizers[0].param_groups[0]["params"]} == {id(m.correction_recon), id(m.correction_weight)}
    assert {id(p) for g in opt.optimizers[1].param_groups for p in g["params"]} == {id(m.correction_bias)}
    assert all("base_lr" in g for g in opt.param_groups)
    t = tokens(seed=5)
    first = m.training_step(t).task_loss.item()
    for _ in range(20):
        opt.zero_grad()
        m.training_step(t).task_loss.backward()
        opt.step()
    assert m.training_step(t).task_loss.item() < first


def test_a_whole_run_trains_with_muon_and_the_published_loss_and_writes_its_terms(tmp_path):
    import json

    from lsae.config import RunConfig
    from lsae.run import execute
    from test_probe import probed

    d = probed(tmp_path, "published", mask={"kind": "topk_layer", "k": [4, 4]}, terms=[], correction="recon_skip",
               train="correction").to_dict()
    d["trainable"].update({"off_value": "zero", "loss": "fvu_plus_matched_kl"})
    d["optim"].update({"matrix_optimizer": "muon", "schedule": "cosine", "min_lr_factor": 1.0, "warmup_steps": 2})
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    rows = [json.loads(line) for line in (tmp_path / "runs" / "published" / "metrics.jsonl").read_text().splitlines()]
    assert all("fvu" in r and "kl_weight" in r for r in rows)
    assert rows[-1]["lr"] == pytest.approx(d["optim"]["lr"])          # no decay after the warm-up
    assert final["eval_matched"]["kl"] > 0


def test_the_mask_reports_each_tokens_kl_and_a_multiplier_can_follow_it():
    from lsae.objectives.controllers import DualAscent
    from lsae.objectives.objective import Objective, Term

    model = unsettled(tiny_model())
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "off_value": "mean",
                                                "mask": {"kind": "threshold", "bandwidth": 0.2, "initial_active": 16.0}})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    out = m.training_step(tokens(seed=2))
    assert out.counts["kl"].hard.shape == out.counts["active"].hard.shape
    assert float(out.counts["kl"].hard.mean()) == pytest.approx(out.metrics["kl"], rel=1e-6)
    assert not out.counts["kl"].ste.requires_grad
    kl = out.metrics["kl"]
    for target, rises in ((10 * kl, True), (kl / 10, False)):     # KL under its target: the count's price rises
        term = Term(count="active", target=target, sense=-1, penalty="linear", driver="kl",
                    controller=DualAscent(target, -1, step_size=1.0, cap=None, ema_momentum=0.0, initial=0.5))
        Objective([term]).update(out.counts)
        assert (term.controller.value > 0.5) == rises


def test_a_whole_run_with_the_count_priced_by_a_kl_target_trains_and_scores_at_its_own_gate(tmp_path):
    from lsae.config import RunConfig
    from lsae.run import execute
    from test_probe import probed

    d = probed(tmp_path, "pilot", correction="recon_skip", train="both", correction_lr=1e-3).to_dict()
    d["objective"]["terms"] = [{"count": "active", "target": 0.05, "sense": "lower", "driven_by": "kl", "penalty": {"kind": "linear"},
                                "controller": {"kind": "dual_ascent", "step_size": 1e-3, "cap": None, "ema_momentum": 0.9, "initial": 1e-3}}]
    d["eval"]["matched"] = None
    final = execute(RunConfig.model_validate(d), model=unsettled(tiny_model()))
    assert "eval_matched" not in final and final["validation_at_k"]["gate_scale"] == 1.0
    assert final["objective"]["active"]["target"] == 0.05


def test_two_terms_on_one_count_are_logged_apart_and_a_lone_term_keeps_its_count_name():
    from lsae.objectives.controllers import DualAscent, PI
    from lsae.objectives.objective import Objective, Term

    ceiling = Term(count="active", target=1792.0, sense=1, penalty="hinge", controller=PI(1792.0, 1, 0.1, 1.0))
    price = Term(count="active", target=0.43, sense=-1, penalty="linear", driver="kl",
                 controller=DualAscent(0.43, -1, step_size=1e-5, cap=None, ema_momentum=0.95, initial=5e-5))
    both = Objective([ceiling, price])
    assert [t.name for t in both.terms] == ["active", "active_by_kl"]
    assert set(both.summary()) == {"active", "active_by_kl"}
    lone = Objective([Term(count="l0", target=1.0, sense=1, penalty="linear", driver="fvu", controller=PI(1.0, 1, 0.1, 0.0))])
    assert lone.terms[0].name == "l0"
