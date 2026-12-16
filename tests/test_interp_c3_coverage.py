"""C3 of the interpretability search (coverage of a unit's causal role by where a condition keeps it): the edit with a
different unit in each context, the KL, the patterns and their sharing, the score, and the whole run on the tiny models."""
import copy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lsae.experiments.interp import context as C, passes, pool
from lsae.experiments.interp.measures import c3_coverage as c3

from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled
from test_interp_harness import THRESHOLD, TOPK, arm_of, build
from test_mask import tokens

MODELS = (lambda: unsettled(tiny_model()), lambda: unsettled(tiny_gated_model()))
ROWS = tiny_tokens(64, seed=11)


@pytest.mark.parametrize("make", MODELS)
def test_the_edit_takes_a_different_unit_in_each_context_on_its_side_only(make):
    model = make()
    m = build(model, THRESHOLD)
    batch = tokens(seed=3)
    g = torch.Generator().manual_seed(0)
    layers, neurons = torch.randint(0, 2, (8,), generator=g), torch.randint(0, 32, (8,), generator=g)
    sides = torch.randint(0, 2, (8,), generator=g)
    where = torch.rand(8, batch.shape[1], generator=g) < 0.6
    edited = passes.original_pass(model, batch, edit=c3.edit_units(m.baseline, layers, neurons, sides, where)).logits
    raw = passes.original_pass(model, batch, capture=True).raw
    for c in range(8):          # each context by itself, with the harness's one-unit edit at the on-side positions
        layer, neuron = int(layers[c]), int(neurons[c])
        on = passes.signs(raw[layer][c, :, neuron], m.baseline[layer, neuron]) == sides[c]
        alone = passes.original_pass(model, batch[c:c + 1], edit=passes.unit_off_in_original(m.baseline, layer, neuron, (where[c] & on)[None]))
        assert torch.allclose(edited[c], alone.logits[0], atol=1e-5)
    clean = passes.original_pass(model, batch).logits
    assert not torch.allclose(edited, clean, atol=1e-5)
    nowhere = passes.original_pass(model, batch, edit=c3.edit_units(m.baseline, layers, neurons, sides, torch.zeros_like(where)))
    assert torch.allclose(nowhere.logits, clean, atol=1e-6)


def test_the_kl_is_the_harnesss_and_keeps_small_differences():
    g = torch.Generator().manual_seed(0)
    a, b = torch.randn(5, 7, 11, generator=g), torch.randn(5, 7, 11, generator=g)
    assert torch.allclose(c3.kl_to_reference(a, a.softmax(-1), b, chunk=2), passes.kl_per_token(a, b), atol=1e-5)
    index = torch.tensor([4, 4, 0])
    assert torch.allclose(c3.kl_to_reference(a, a.softmax(-1), b[:3], index), passes.kl_per_token(a[index], b[:3]), atol=1e-5)
    assert torch.equal(c3.kl_to_reference(a, a.softmax(-1), a), torch.zeros(5, 7))
    near = a + 1e-3 * torch.randn(a.shape, generator=g)        # a KL of about 1e-7: against double precision
    exact = (a.double().log_softmax(-1).exp() * (a.double().log_softmax(-1) - near.double().log_softmax(-1))).sum(-1)
    assert torch.allclose(c3.kl_to_reference(a, a.softmax(-1), near).double(), exact, rtol=1e-3, atol=1e-10)


def test_contexts_are_above_the_units_median_and_at_most_sixteen():
    g = np.random.default_rng(0)
    largest = g.gamma(1.0, 1.0, (64, 5))
    largest[:, 3] = 0.0                      # a unit that never fires on its side
    largest[:40, 4] = 0.0                    # one that fires in 24 contexts only
    chosen = c3.choose_contexts(largest, contexts=16, seed=0)
    assert chosen.shape == (5, 16)
    for unit in range(3):
        assert (chosen[unit] >= 0).all() and len(set(chosen[unit])) == 16
        assert (largest[chosen[unit], unit] > np.median(largest[:, unit])).all()
    assert (chosen[3] == -1).all()
    assert (chosen[4] >= 40).all()
    assert np.array_equal(chosen, c3.choose_contexts(largest, contexts=16, seed=0))


def test_the_patterns_of_a_unit_and_the_passes_they_share():
    g = np.random.default_rng(1)
    onside = g.random((3, 10)) < 0.6
    onside[:, 0] = False
    deviation = np.where(onside, g.random((3, 10)), 0).astype(np.float32)
    keep_a = onside & (deviation > 0.6)
    keep_a[0, 1] = True                      # kept where the unmodified model has it on the other side: counts, restores nothing
    onside[0, 1] = False
    deviation[0, 1] = 0
    nowhere, everywhere = np.zeros_like(onside), np.ones_like(onside)
    kept = np.stack([keep_a, nowhere, everywhere])
    ablations = c3.unit_ablations(onside, deviation, kept, np.random.default_rng(0))
    assert ablations.shape == (1 + 8 * 3, 3, 10) and np.array_equal(ablations[0], onside)
    assert not (ablations & ~onside).any()
    count = int(keep_a.sum())
    assert np.array_equal(ablations[1], onside & ~keep_a) and np.array_equal(ablations[2], onside & keep_a)
    largest, random, smallest = ablations[4], ablations[6], ablations[8]         # each reference alone ablated
    assert largest.sum() == random.sum() == smallest.sum() == count
    assert deviation[largest].min() >= deviation[onside & ~largest].max()
    assert deviation[smallest].max() <= deviation[onside & ~smallest].min()
    assert np.array_equal(ablations[3], onside & ~largest)
    # kept nowhere: restored is everything ablated, its inverse nothing; kept everywhere: the other way round
    assert np.array_equal(ablations[9], onside) and not ablations[10].any()
    assert not ablations[17].any() and np.array_equal(ablations[18], onside) and np.array_equal(ablations[20], onside)
    slots, where, job_of = c3.distinct_jobs(ablations)
    assert len(slots) < ablations.any(-1).sum()                        # shared passes
    assert len({(s, w.tobytes()) for s, w in zip(slots, where)}) == len(slots)
    for pattern in range(ablations.shape[0]):
        for context in range(3):
            job = job_of[pattern, context]
            if job < 0:
                assert not ablations[pattern, context].any()
            else:
                assert slots[job] == context and np.array_equal(where[job], ablations[pattern, context])


def test_the_score_is_the_cards():
    effects = np.zeros((4, 9))
    effects[:, 0] = [2.0, 2.0, 2.0, 1e-9]
    effects[:, 1] = [0.5, 0.5, 0.5, 0.0]         # restored where kept: recovery 0.75
    effects[:, 2] = [1.8, 0.4, 1.8, 0.0]         # the kept positions alone ablated: inverse 0.1, 0.8, 0.1
    effects[:, 3:] = 2.0
    got = c3.scores(effects, kept=np.array([[10], [10], [60], [10]]), positions=np.array([100, 100, 100, 100]))
    assert got["scored"].tolist() == [True, True, True, False]
    kept = got["conditions"][0]["kept"]
    assert kept["recovery"][:3] == pytest.approx([0.75, 0.75, 0.75]) and kept["inverse"][:3] == pytest.approx([0.1, 0.8, 0.1])
    assert kept["score"][:3] == pytest.approx([0.75, 0.2, 0.0])       # min(recovery, 1 - inverse); 0 when kept on over half
    assert np.isnan(kept["score"][3]) and np.isnan(kept["recovery"][3])
    assert got["conditions"][0]["largest"]["score"][0] == pytest.approx(0.0)


class Store:
    def rows(self, span):
        return ROWS


def context_of(model, tmp_path, quick=False):
    m = build(model, THRESHOLD)
    with torch.no_grad():
        m.threshold.mul_(torch.linspace(0.6, 1.4, m.n_neurons))
    arms = {"method@128": arm_of(m, "method@128"), "topk@128": arm_of(build(model, TOPK), "topk@128"),
            "method=topk@128": arm_of(m, "method=topk@128"), "cutoff@128": arm_of(copy.deepcopy(m), "cutoff@128")}
    arms["method=topk@128"].gate_scale = 1.3                  # the same mask at another scale: ``ready`` must set it
    with torch.no_grad():
        arms["cutoff@128"]._mask.threshold.fill_(float(m.threshold.mean()))
    usages = {key: pool.usage(arm, ROWS[:32], 8)["counts"] for key, arm in arms.items()}
    drawn = pool.draw(usages, per_layer=6, seed=1)
    ctx = C.Context("il06", "discovery", model, Store(), tmp_path, quick, batch_contexts=8, usages={"42": usages},
                    pool={"units": drawn["units"], "q": drawn["q"]})
    ctx._loaded = (42, arms)
    return ctx, arms


@pytest.mark.parametrize("make", MODELS)
def test_the_run_gives_each_units_effects_as_computed_by_hand_and_continues_from_what_is_saved(make, tmp_path):
    model = make()
    ctx, arms = context_of(model, tmp_path)
    result = c3.run(ctx, draws=50)
    arrays = result["arrays"]
    assert result["conditions_present"] == list(arms) and result["passes"]["run"] < result["passes"]["without_sharing"]
    units, baseline = arrays["units"], arms["method@128"].ready().baseline
    assert arrays["E_all"].shape == (12,) and np.array_equal(units, ctx.pool["units"])
    checked = 0
    for draw in np.flatnonzero(arrays["positions"] > 0)[:6]:
        layer, neuron, side = units[draw].tolist()
        rows = arrays["contexts"][draw]
        rows = rows[rows >= 0]
        batch = torch.from_numpy(ROWS[rows].astype(np.int64))
        assert len(rows) == 16 and arrays["positions"][draw] == 16 * (ROWS.shape[1] - 1)
        clean = passes.original_pass(model, batch, capture=True)
        on = passes.signs(clean.raw[layer][..., neuron], baseline[layer, neuron]) == side
        on[:, 0] = False
        assert on.any(1).all()                                   # the unit fires in every context chosen for it

        def effect(ablated):
            edited = passes.original_pass(model, batch, edit=passes.unit_off_in_original(baseline, layer, neuron, ablated))
            return float(passes.kl_per_token(clean.logits, edited.logits)[:, 1:].double().sum())

        everything = effect(on)
        assert arrays["E_all"][draw] == pytest.approx(everything, rel=2e-3, abs=1e-6)
        assert arrays["onside_positions"][draw] == int(on.sum())
        for key, arm in arms.items():
            done = passes.sparse_pass(arm.ready(), batch, record=True)
            keep = done.kept[layer][..., neuron] & (passes.signs(done.raw[layer][..., neuron], baseline[layer, neuron]) == side)
            keep[:, 0] = False
            name = f"s42|{key}"
            assert arrays[f"{name}|kept_positions"][draw] == int(keep.sum())
            assert arrays[f"{name}|kept|E"][draw] == pytest.approx(effect(on & ~keep), rel=2e-3, abs=1e-6)
            assert arrays[f"{name}|kept|E_inverse"][draw] == pytest.approx(effect(on & keep), rel=2e-3, abs=1e-6)
            if arrays["scored"][draw]:
                recovery, inverse = 1 - effect(on & ~keep) / everything, 1 - effect(on & keep) / everything
                expected = 0.0 if keep.sum() > 0.5 * 16 * (ROWS.shape[1] - 1) else min(recovery, 1 - inverse)
                assert arrays[f"{name}|kept|score"][draw] == pytest.approx(expected, abs=2e-3)
                # the largest-deviation reference: the same number of on-side positions, the largest ones
                count = min(int(keep.sum()), int(on.sum()))
                size = torch.where(on, (clean.raw[layer][..., neuron] - baseline[layer, neuron]).abs(), torch.tensor(-1.0))
                top = torch.zeros(on.numel(), dtype=torch.bool)
                top[size.flatten().argsort(descending=True, stable=True)[:count]] = True
                assert arrays[f"{name}|largest|E"][draw] == pytest.approx(effect(on & ~top.view_as(on)), rel=2e-3, abs=1e-6)
                checked += 1
    assert checked > 0
    # the two conditions on one mask were read at their own scales
    assert not np.array_equal(arrays["s42|method@128|kept_positions"], arrays["s42|method=topk@128|kept_positions"])
    assert arrays["s42|method=topk@128|kept_positions"].sum() < arrays["s42|method@128|kept_positions"].sum()
    # the reading: every condition, the contrasts that have both sides, the others named
    assert set(result["conditions"]) == set(arms) and "method=topk@128 less topk@128" in result["contrasts"]
    assert {"usage_weighted", "uniform_over_units", "fixed_layer_weights", "without_top_1pct_by_usage"} <= set(
        result["contrasts"]["method=topk@128 less topk@128"]["score"])
    assert any(entry["contrast"] == "topk@128 less m2@128" for entry in result["missing"])
    assert result["gate"]["noise_floor"].startswith("missing")
    again = c3.read(arrays, draws=50)
    assert again["contrasts"]["method=topk@128 less topk@128"]["score"]["usage_weighted"]["difference"] == pytest.approx(
        result["contrasts"]["method=topk@128 less topk@128"]["score"]["usage_weighted"]["difference"])
    # a second run reads what the first saved and runs no pass
    assert (tmp_path / "c3_coverage-stage.npz").exists() and (tmp_path / "c3_coverage-progress.npz").exists()
    second = c3.run(ctx, draws=50)
    assert second["passes"]["in_this_job"] == 0
    for name, value in arrays.items():
        assert np.array_equal(second["arrays"][name], value, equal_nan=True), name


def test_the_run_under_quick_with_fewer_contexts_than_sixteen(tmp_path):
    ctx, arms = context_of(unsettled(tiny_model()), tmp_path, quick=True)
    result = c3.run(ctx, draws=20)
    arrays = result["arrays"]
    assert result["rows_contexts_are_chosen_from"] == 16
    assert ((arrays["contexts"] >= 0).sum(1) <= 8).all() and result["units_with_fewer_contexts"] > 0
    assert np.isfinite(arrays["s42|topk@128|kept|score"][arrays["scored"]]).all()
