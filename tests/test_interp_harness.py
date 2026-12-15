"""The interpretability search's shared harness (plans/2026-12-15-interpretability-search.md): passes with edits, the
equal-KL scale, the pool and its weights, the paired bootstrap, and C1."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lsae.config import NeuronMaskSection
from lsae.data.fused import forward
from lsae.experiments.interp import assets, passes, pool, stats
from lsae.experiments.interp.measures import c1_seed_agreement as c1
from lsae.trainables.mask import NeuronMask

from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled
from test_mask import tokens

MODELS = (lambda: unsettled(tiny_model()), lambda: unsettled(tiny_gated_model()))   # the second runs through hooks, as Qwen3 does
ROWS = tiny_tokens(32, seed=9)
CFG = SimpleNamespace(eval=SimpleNamespace(batch_contexts=8))


def build(model, mask, form="recon_skip"):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "correction": form,
                                                "train": "correction", "mask": mask})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():       # a correction that does something, as a trained one does
        m.correction_weight.add_(0.05 * torch.randn(m.correction_weight.shape, generator=g))
        m.correction_recon.add_(0.05 * torch.randn(m.correction_recon.shape, generator=g))
        if form == "recon_skip_rank1":
            m.correction_rank1_out.add_(0.3 * torch.randn(m.correction_rank1_out.shape, generator=g))
    return m


TOPK = {"kind": "topk_layer", "k": [8, 8]}
THRESHOLD = {"kind": "threshold", "bandwidth": 0.2, "initial_active": 16.0}


def arm_of(mask, key="arm"):
    return assets.Arm(key, None, CFG, 1, 1.0, None, mask)


@pytest.mark.parametrize("make", MODELS)
@pytest.mark.parametrize("mask,form", [(TOPK, "recon_skip"), (THRESHOLD, "recon_skip"), (TOPK, "recon_skip_rank1")])
def test_a_pass_without_an_edit_is_the_masks_own_pass_and_records_what_it_kept(make, mask, form):
    model = make()
    m = build(model, mask, form)
    batch = tokens(seed=3)
    logits, _, kept = m.masked(batch)
    done = passes.sparse_pass(m, batch, record=True)
    assert torch.allclose(done.logits, logits, atol=1e-6)
    assert torch.equal(torch.stack(done.kept, dim=2), kept)
    # an edit that changes nothing changes nothing, with the rank-1 sums taken again
    same = passes.sparse_pass(m, batch, edit=lambda layer, raw, out, keep: (out, keep))
    assert torch.allclose(same.logits, logits, atol=1e-6)


@pytest.mark.parametrize("make", MODELS)
def test_switching_one_firing_off_is_the_pass_with_that_firing_at_its_off_value(make):
    model = make()
    m = build(model, THRESHOLD)
    batch = tokens(seed=3)
    kept = m.kept(batch)
    firings = []
    for context in range(batch.shape[0]):          # one kept firing in each context
        found = kept[context, 1:].nonzero()
        p, layer, neuron = found[len(found) // 2].tolist()
        firings.append((context, p + 1, layer, neuron))
    firings = torch.tensor(firings)
    edited = passes.sparse_pass(m, batch, edit=passes.switch_off(m, firings), record=True)

    def by_hand(layer, acts):
        out = m._mask_layer(layer, acts, None, training=False)[0].clone()
        for c, p, l, n in firings.tolist():
            if l == layer:
                out[c, p, n] = m.baseline[l, n]
        return out

    expected = forward(model, batch, mlp_post=by_hand, mlp_out=m._correct).logits
    assert torch.allclose(edited.logits, expected, atol=1e-6)
    assert not torch.allclose(edited.logits, m.masked_logits(batch)[0], atol=1e-6)
    for c, p, l, n in firings.tolist():
        assert not edited.kept[l][c, p, n]
    # nothing before the firing's position moves: a context's edit reaches only later positions
    plain = m.masked_logits(batch)[0]
    for c, p, _, _ in firings.tolist():
        assert torch.allclose(edited.logits[c, :p], plain[c, :p], atol=1e-6)


@pytest.mark.parametrize("make", MODELS)
def test_a_firing_switched_off_leaves_the_rank_1_term_too(make):
    model = make()
    m = build(model, TOPK, "recon_skip_rank1")
    batch = tokens(seed=3)
    layer = 0
    seen = {}

    def all_positive_off(at, raw, out, keep):
        if at != layer:
            return out, keep
        positive = keep & (raw > 0)
        seen["raw"] = raw
        return torch.where(positive, m.baseline[at].to(out.dtype), out), keep & ~positive

    edited = passes.sparse_pass(m, batch, edit=all_positive_off)
    # layer 0 is the first to run, so its sums are untouched by later layers only if read before they run: take them again
    p = m.correction_rank1_in[layer]
    assert torch.allclose(((torch.zeros_like(seen["raw"], dtype=torch.bool)).to(p.dtype) @ p[0]), torch.zeros(batch.shape))

    def stale(at, acts):        # the same activations with the rank-1 sums left as the mask made them
        out, _, keep = m._mask_layer(at, acts, None, training=False)
        if at == layer:
            out = torch.where(keep & (acts > 0), m.baseline[at].to(out.dtype), out)
        return out

    wrong = forward(model, batch, mlp_post=stale, mlp_out=m._correct).logits
    assert not torch.allclose(edited.logits, wrong, atol=1e-6)


@pytest.mark.parametrize("make", MODELS)
def test_a_unit_off_and_values_patched_in(make):
    model = make()
    m = build(model, THRESHOLD)
    batch = tokens(seed=3)
    done = passes.sparse_pass(m, batch, record=True)
    layer, neuron = 1, int(done.kept[1][:, 1:].sum((0, 1)).argmax())
    where = done.kept[layer][..., neuron]
    off = passes.sparse_pass(m, batch, edit=passes.unit_off(m, layer, neuron, where), record=True)
    assert not off.kept[layer][..., neuron].any()
    assert not torch.allclose(off.logits, done.logits, atol=1e-6)
    # the unit's own values patched back in: the pass is the unedited one
    value = torch.where(done.kept[layer][..., [neuron]], done.raw[layer][..., [neuron]], m.baseline[layer, neuron])
    back = passes.sparse_pass(m, batch, edit=passes.set_units({layer: (torch.tensor([neuron]), value)}))
    assert torch.allclose(back.logits, done.logits, atol=1e-6)
    # in the unmodified model: the neuron at its off value where asked, and only there
    original = passes.original_pass(model, batch, capture=True)
    edited = passes.original_pass(model, batch, edit=passes.unit_off_in_original(m.baseline, layer, neuron, where))
    assert torch.allclose(original.logits, forward(model, batch).logits, atol=1e-6)
    assert not torch.allclose(edited.logits, original.logits, atol=1e-6)
    nowhere = passes.original_pass(model, batch, edit=passes.unit_off_in_original(m.baseline, layer, neuron, torch.zeros_like(where)))
    assert torch.allclose(nowhere.logits, original.logits, atol=1e-6)


def test_kl_per_token_and_signs():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(5, 7, 11, generator=g), torch.randn(5, 7, 11, generator=g)
    la, lb = a.log_softmax(-1), b.log_softmax(-1)
    assert torch.allclose(passes.kl_per_token(a, b, chunk=2), (la.exp() * (la - lb)).sum(-1), atol=1e-6)
    assert torch.allclose(passes.kl_per_token(a, a), torch.zeros(5, 7), atol=1e-6)
    assert passes.signs(torch.tensor([1.0, -1.0, 0.5]), torch.tensor([0.0, 0.0, 1.0])).tolist() == [0, 1, 1]


@pytest.mark.parametrize("make", MODELS)
def test_usage_counts_every_kept_firing_once_by_sign(make):
    model = make()
    m = build(model, THRESHOLD)
    used = pool.usage(arm_of(m), ROWS, 8)
    total = sum(float(m.masked_logits(batch)[1][:, 1:].sum()) for batch in pool.batches(ROWS, 8, "cpu"))
    assert used["counts"].sum() == pytest.approx(total)
    assert used["tokens"] == ROWS.shape[0] * (ROWS.shape[1] - 1)
    assert used["counts"].shape == (m.n_layers, m.n_neurons, 2)


def test_the_pool_is_drawn_in_every_layer_with_the_mean_share_and_leaves_out_what_is_excluded():
    g = np.random.default_rng(0)
    a, b = g.integers(0, 50, (2, 32, 2)).astype(float), g.integers(0, 50, (2, 32, 2)).astype(float)
    q = pool.probabilities({"a": a, "b": b})
    assert np.allclose(q.sum(1), 1)
    expected = (a.reshape(2, -1) / a.reshape(2, -1).sum(1, keepdims=True) + b.reshape(2, -1) / b.reshape(2, -1).sum(1, keepdims=True)) / 2
    assert np.allclose(q, expected)
    drawn = pool.draw({"a": a, "b": b}, per_layer=40, seed=1)
    assert drawn["units"].shape == (80, 3) and (drawn["units"][:40, 0] == 0).all() and (drawn["units"][40:, 0] == 1).all()
    layer, neuron, sign = drawn["units"][5]
    assert drawn["q"][5] == pytest.approx(q[layer, neuron * 2 + sign])
    assert np.allclose(pool.usage_of(a, drawn["units"]), a[drawn["units"][:, 0], drawn["units"][:, 1], drawn["units"][:, 2]])
    again = pool.draw({"a": a, "b": b}, per_layer=40, seed=2, exclude=drawn["units"])
    assert not {tuple(u) for u in again["units"].tolist()} & {tuple(u) for u in drawn["units"].tolist()}


def test_the_weights_recover_each_arms_own_usage_weighted_mean():
    g = np.random.default_rng(0)
    usage_a, usage_b = g.gamma(0.5, 10, (3, 200, 2)), g.gamma(0.5, 10, (3, 200, 2))
    score = g.normal(size=(3, 200, 2)) + 0.02 * usage_a       # a score that goes with arm a's usage
    drawn = pool.draw({"a": usage_a, "b": usage_b}, per_layer=20000, seed=3)
    units, layer = drawn["units"], drawn["units"][:, 0]
    s = score[units[:, 0], units[:, 1], units[:, 2]]
    for usage in (usage_a, usage_b):
        truth = float((usage * score).sum() / usage.sum())
        got = stats.estimates(s, pool.usage_of(usage, units), drawn["q"], layer)
        assert got["usage_weighted"] == pytest.approx(truth, abs=0.03)
    assert stats.estimates(s, pool.usage_of(usage_a, units), drawn["q"], layer)["uniform_over_units"] == pytest.approx(float(score.mean()), abs=0.03)
    fixed = np.mean([(usage_a[l] * score[l]).sum() / usage_a[l].sum() for l in range(3)])
    assert stats.estimates(s, pool.usage_of(usage_a, units), drawn["q"], layer)["fixed_layer_weights"] == pytest.approx(float(fixed), abs=0.03)


def test_the_paired_bootstrap_sees_a_difference_that_is_there_and_not_one_that_is_not():
    g = np.random.default_rng(1)
    n = 600
    layer = np.repeat(np.arange(6), n // 6)
    q, usage = np.full(n, 1 / 100), g.gamma(2, 5, n)
    base = g.normal(size=n)
    better = base + 0.2 + 0.1 * g.normal(size=n)
    same = base + 0.1 * g.normal(size=n)
    ahead = stats.paired(better, base, usage, usage, q, layer, draws=400)
    assert ahead["difference"] == pytest.approx(0.2, abs=0.03) and ahead["low"] > 0
    assert stats.reading(ahead) == "ahead" and stats.reading(ahead, margin=0.5) == "level"
    level = stats.paired(same, base, usage, usage, q, layer, draws=400)
    assert stats.reading(level) == "level"
    behind = stats.paired(base, better, usage, usage, q, layer, draws=400, estimate="fixed_layer_weights")
    assert stats.reading(behind) == "behind"
    # a unit with no score in an arm is left out of that arm's mean, and a seed with none out of a unit's mean
    holes = base.copy()
    holes[:50] = np.nan
    assert np.isfinite(stats.estimates(holes, usage, q, layer)["usage_weighted"])
    assert stats.estimates(holes, usage, q, layer)["scored"] == n - 50
    assert np.allclose(stats.mean_over_seeds([np.array([1.0, np.nan, np.nan]), np.array([3.0, 2.0, np.nan])]), [2.0, 2.0, np.nan], equal_nan=True)
    assert len(stats.by_keep_rate(base, usage, q)) == 10


@pytest.mark.parametrize("make", MODELS)
def test_the_method_scaled_to_a_kl_reaches_it_from_either_side_and_is_left_as_it_was(make):
    model = make()
    arm = arm_of(build(model, THRESHOLD))
    arm.gate_scale = 1.4
    target = assets.kl_of(model, arm, ROWS)
    arm.gate_scale = 1.0
    start = assets.kl_of(model, arm, ROWS)
    assert target["kl"] > start["kl"] and target["active"] < start["active"]      # a larger factor keeps fewer and costs more
    found = assets.match_kl(model, arm, ROWS, target["kl"], tolerance=0.02)
    assert arm.gate_scale == 1.0
    assert found["kl"] == pytest.approx(target["kl"], rel=0.05)
    assert found["gate_scale"] > 1.0 and found["active"] < start["active"]
    arm.gate_scale = 2.0                                                            # from above the target as well
    back = assets.match_kl(model, arm, ROWS, target["kl"], tolerance=0.02)
    assert back["kl"] == pytest.approx(target["kl"], rel=0.05) and back["gate_scale"] < 2.0
    with pytest.raises(ValueError):
        assets.match_kl(model, arm_of(build(model, TOPK)), ROWS, 0.1)


def test_the_shuffled_control_permutes_thresholds_within_a_layer_and_nothing_else():
    model = unsettled(tiny_model())
    m = build(model, THRESHOLD)
    with torch.no_grad():
        m.threshold.mul_(torch.linspace(0.5, 1.5, m.n_neurons))
    control = assets.shuffled(arm_of(m), seed=0)
    for layer in range(m.n_layers):
        assert torch.equal(control._mask.threshold[layer].sort().values, m.threshold[layer].sort().values)
        assert not torch.equal(control._mask.threshold[layer], m.threshold[layer])
    assert torch.equal(control._mask.correction_recon, m.correction_recon) and control._mask is not m


def test_arm_names_are_the_reported_runs_then_their_repeats_with_a_checkpoint(tmp_path):
    assert assets.candidates("il06", "method", 128, 42) == ["il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42",
                                                            "il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K3584-s42"]
    assert assets.candidates("il06", "cutoff", 64, 0)[1] == "il06-cutoff-track-rcorr-fresh-b1-lr0.0001-ck-K1792-s0"
    assert assets.candidates("il17", "topk", 128, 1)[1] == "il17-topk-rcorr-fresh-b1-lr3e-05-ck-K3584-s1"
    assert assets.candidates("il17", "m2", 64, 42)[0] == "il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s42"
    assert assets.find("il06", "method", 128, 42, tmp_path) is None
    run = tmp_path / assets.candidates("il06", "method", 128, 42)[1]
    run.mkdir()
    (run / "checkpoint.pt").write_bytes(b"")
    (run / "config.yaml").write_text("")
    assert assets.find("il06", "method", 128, 42, tmp_path) == run


@pytest.mark.parametrize("make", MODELS)
def test_c1_runs_of_one_mask_agree_fully_and_of_different_thresholds_less(make):
    model = make()
    m = build(model, THRESHOLD)
    with torch.no_grad():
        m.threshold.mul_(torch.linspace(0.7, 1.3, m.n_neurons))
    same = c1.agreement([arm_of(m), arm_of(copy.deepcopy(m))], ROWS, 8)
    assert same["kept_overlap"] == pytest.approx(1.0) and same["usage_correlation"] == pytest.approx(1.0)
    other = copy.deepcopy(m)
    with torch.no_grad():
        top, bottom = m.threshold.max(-1, keepdim=True).values, m.threshold.min(-1, keepdim=True).values
        other.threshold.copy_(top + bottom - m.threshold)        # each layer's order turned round
    differ = c1.agreement([arm_of(m), arm_of(other), arm_of(copy.deepcopy(m))], ROWS, 8)
    assert differ["kept_overlap"] < 1.0 and len(differ["kept_overlap_by_pair"]) == 3 and len(differ["kept_overlap_by_layer"]) == m.n_layers
    assert differ["kept_overlap_by_pair"][1] == pytest.approx(1.0)      # the first and third are the same mask
    t = c1.thresholds([arm_of(m), arm_of(other)])
    assert t["threshold_correlation"] < 0 and t["threshold_correlation_by_layer"] == pytest.approx([-1.0] * m.n_layers)
