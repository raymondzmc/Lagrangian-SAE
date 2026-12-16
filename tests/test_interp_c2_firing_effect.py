"""C2 of the interpretability search (the effect of one kept firing): the passes on the tiny models, by hand, and the
readings on made-up arrays."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lsae.data.fused import forward
from lsae.experiments.interp import passes
from lsae.experiments.interp.measures import c2_firing_effect as c2

from helpers import tiny_tokens
from test_interp_harness import MODELS, THRESHOLD, TOPK, arm_of, build

ROWS = tiny_tokens(24, seed=5)


def arms_of(model):
    scaled = arm_of(build(model, THRESHOLD), "method=topk@128")
    scaled.gate_scale = 1.3
    return {"method@128": arm_of(scaled._mask, "method@128"), "method=topk@128": scaled,
            "topk@128": arm_of(build(model, TOPK), "topk@128"), "m2@128": arm_of(build(model, TOPK, "recon_skip_rank1"), "m2@128")}


def later_sum(reference, logits, context, position):
    return float(passes.kl_per_token(reference[context:context + 1], logits[context:context + 1])[0, position:].sum())


def test_tokens_are_one_a_context_seeded_and_an_even_number():
    chosen = c2.choose_tokens(contexts=25, positions=12, first=1, n=2048)
    assert len(chosen["context"]) == 24 and len(set(chosen["context"].tolist())) == 24
    assert chosen["position"].min() >= 1 and chosen["position"].max() <= 11
    again = c2.choose_tokens(contexts=25, positions=12, first=1, n=2048)
    assert all(np.array_equal(chosen[name], again[name]) for name in chosen)
    assert len(c2.choose_tokens(3000, 256, 1, 2048)["context"]) == 2048


@pytest.mark.parametrize("make", MODELS)
def test_each_contexts_numbers_are_those_of_its_firing_edited_alone(make):
    model = make()
    arms = arms_of(model)
    chosen = c2.choose_tokens(ROWS.shape[0], ROWS.shape[1], 1, 8, seed=3)
    tokens = torch.from_numpy(ROWS[chosen["context"]]).long()
    position, u = torch.from_numpy(chosen["position"]), torch.from_numpy(chosen["u"])
    got = c2.measure_batch(model, arms, tokens, position, u)
    clean = forward(model, tokens).logits
    assert set(got) == set(arms)
    for key, arm in arms.items():
        mask, cond = arm.ready(), got[key]
        plain = passes.sparse_pass(mask, tokens, record=True)
        kept = torch.stack(plain.kept, dim=2)                                   # [contexts, positions, layers, neurons]
        assert cond["before"].max() < 1e-6                                       # nothing before the firing moves
        for c in range(tokens.shape[0]):
            p, layer, neuron = int(position[c]), int(cond["layer"][c]), int(cond["neuron"][c])
            at = kept[c, p]
            assert cond["count"][c] == int(at.sum()) and at[layer, neuron]
            # the firing is the floor(u * count)-th kept at the token, in (layer, neuron) order
            assert at.flatten().nonzero()[:, 0].tolist()[int(float(u[c]) * int(at.sum()))] == layer * mask.n_neurons + neuron
            value, off = float(plain.raw[layer][c, p, neuron]), float(mask.baseline[layer, neuron])
            assert cond["sign"][c] == int(value < off)
            assert cond["deviation"][c] == pytest.approx(abs(value - off), rel=1e-5)
            assert cond["magnitude"][c] == pytest.approx(abs(value - off) / float(mask._scale(layer).expand(mask.n_neurons)[neuron]), rel=1e-5)
            one = torch.tensor([[c, p, layer, neuron]])
            alone = passes.sparse_pass(arm.ready(), tokens, edit=passes.switch_off(mask, one)).logits
            assert cond["effect"][c] == pytest.approx(later_sum(plain.logits, alone, c, p), abs=1e-6)
            assert cond["own"][c] == pytest.approx(float(passes.kl_per_token(plain.logits[c:c + 1], alone[c:c + 1])[0, p]), abs=1e-6)
            assert 0 < cond["own"][c] <= cond["effect"][c] + 1e-9
            # resampled: the neuron's activation at the paired context's token, in place of the mean
            donor = plain.raw[layer][c ^ 1, int(position[c ^ 1]), neuron]

            def patched(at_layer, raw, out, keep, c=c, p=p, layer=layer, neuron=neuron, donor=donor):
                if at_layer == layer:
                    out = out.clone()
                    out[c, p, neuron] = donor
                return out, keep

            swapped = passes.sparse_pass(arm.ready(), tokens, edit=patched).logits
            assert cond["resample"][c] == pytest.approx(later_sum(plain.logits, swapped, c, p), abs=1e-6)
            assert cond["donor_deviation"][c] == pytest.approx(abs(float(donor) - off), rel=1e-4, abs=1e-7)
            # the same neuron at the same position at the mask's off value in the unmodified model
            where = torch.zeros(tokens.shape, dtype=torch.bool)
            where[c, p] = True
            edited = passes.original_pass(model, tokens, edit=passes.unit_off_in_original(mask.baseline, layer, neuron, where)).logits
            assert cond["original"][c] == pytest.approx(later_sum(clean, edited, c, p), abs=1e-6)
            assert cond["original"][c] > 0
    # conditions that share a mask were each run at their own scale
    assert got["method=topk@128"]["count"].sum() < got["method@128"]["count"].sum()
    assert (got["topk@128"]["count"] == 16).all()


def test_a_token_where_nothing_is_kept_has_no_firing_and_the_rest_are_unchanged():
    model = MODELS[0]()
    arm = arm_of(build(model, THRESHOLD), "method@128")
    chosen = c2.choose_tokens(ROWS.shape[0], ROWS.shape[1], 1, 8, seed=3)
    tokens = torch.from_numpy(ROWS[chosen["context"]]).long()
    position, u = torch.from_numpy(chosen["position"]), torch.from_numpy(chosen["u"])
    arm.gate_scale = 1e6
    none = c2.measure_batch(model, {"method@128": arm}, tokens, position, u)["method@128"]
    assert (none["count"] == 0).all() and np.isnan(none["effect"]).all() and (none["layer"] == -1).all()
    assert np.isnan(none["original"]).all() and np.isnan(none["resample"]).all()


@pytest.mark.parametrize("make", MODELS)
def test_the_numbers_do_not_depend_on_the_batch_size(make):
    model = make()
    arms = arms_of(model)
    chosen = c2.choose_tokens(ROWS.shape[0], ROWS.shape[1], 1, 16, seed=4)
    whole, sizes = c2.measure(model, arms, ROWS, chosen, batch=16)
    halves, sizes_2 = c2.measure(model, arms, ROWS, chosen, batch=4)
    assert sizes == [16] and sizes_2 == [4] * 4
    for key in arms:
        assert np.array_equal(whole[key]["layer"], halves[key]["layer"]) and np.array_equal(whole[key]["neuron"], halves[key]["neuron"])
        for name in ("effect", "own", "resample", "original", "magnitude"):
            assert np.allclose(whole[key][name], halves[key][name], atol=1e-6, equal_nan=True)


def made_up(n=600, seed=0, factor=1.0, layers=6, counts=None):
    g = np.random.default_rng(seed)
    layer = g.integers(0, layers, n)
    base = np.exp(np.random.default_rng(99).normal(size=n)) * 1e-3          # the token's own level, shared by conditions
    cond = {"layer": layer, "neuron": g.integers(0, 32, n), "sign": g.integers(0, 2, n),
            "count": np.full(n, 12) if counts is None else counts, "before": np.zeros(n),
            "magnitude": np.ones(n), "deviation": np.ones(n)}
    for field in c2.FIELDS:
        cond[field] = base * factor * np.exp(0.1 * g.normal(size=n))
    return cond


def test_summaries_by_hand():
    x = np.array([1.0, 2.0, 3.0, 10.0, np.nan])
    count, layer = np.array([1, 1, 1, 5, 9]), np.array([0, 0, 1, 1, -1])
    assert c2.stat("median", x, count, layer, 2.5) == 2.5
    assert c2.stat("mean", x, count, layer, 2.5) == 4.0
    assert c2.stat("share_under_floor", x, count, layer, 2.5) == 0.5
    assert c2.stat("median_by_count", x, count, layer, 2.5) == 10.0
    assert c2.stat("mean_by_count", x, count, layer, 2.5) == pytest.approx(56 / 8)
    assert c2.stat("share_under_floor_by_count", x, count, layer, 2.5) == pytest.approx(2 / 8)
    assert c2.stat("median_fixed_layers", x, count, layer, 2.5) == pytest.approx((1.5 + 6.5) / 2)
    assert np.isnan(c2.stat("median", np.array([np.nan]), np.array([1]), np.array([-1]), 1.0))
    assert c2.weighted_median(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 1.0])) == 2.0


def test_the_readings_see_a_difference_that_is_there_and_not_one_that_is_not():
    g = np.random.default_rng(5)
    per = {"topk@128": made_up(seed=1), "m2@128": made_up(seed=2), "cutoff@128": made_up(seed=3, counts=g.integers(5, 30, 600)),
           "method=topk@128": made_up(seed=4, factor=1.5, counts=g.integers(5, 30, 600)),
           "method=cutoff@128": made_up(seed=5, factor=0.6, counts=g.integers(5, 30, 600)),
           "method@128": made_up(seed=6, factor=1.02), "shuffled@128": made_up(seed=7, factor=0.5)}
    per["method=topk@128"]["effect"][:7] = np.nan
    got = c2.readings(per, n_layers=6, draws=200)
    assert got["floor"]["effect"] == pytest.approx(np.percentile(per["topk@128"]["effect"], 10))
    assert got["conditions"]["topk@128"]["effect"]["share_under_floor"] == pytest.approx(0.1, abs=0.01)
    assert got["conditions"]["method=topk@128"]["effect"]["tokens_without_a_firing"] == 7
    assert len(got["conditions"]["topk@128"]["effect"]["by_layer_third"]) == 3 and len(c2.thirds(2)) == 2
    ahead = got["contrasts"]["method=topk@128 - topk@128"]
    assert ahead["role"] == "equal_kl" and ahead["effect"]["reading"]["median"] == "ahead"
    assert ahead["effect"]["median"]["difference"] == pytest.approx(0.5 * ahead["effect"]["median"]["b"], rel=0.15)
    assert ahead["effect"]["median"]["low"] > 0 and ahead["effect"]["share_of_tokens_a_above_b"] > 0.9
    assert ahead["effect"]["tokens_scored_in_both"] == 593
    assert len(ahead["effect"]["by_layer_third"]) == 3 and all(part["low"] > 0 for part in ahead["effect"]["by_layer_third"])
    assert len(ahead["effect"]["by_count_decile"]) == 10 and ahead["effect"]["by_count_decile"][0]["count_of"] == "a"
    assert "by_count_decile" in ahead["resample"] and ahead["own"]["by_count_decile"] == []
    behind = got["contrasts"]["method=cutoff@128 - cutoff@128"]
    assert behind["effect"]["reading"] == {"median": "behind", "median_by_count": "behind", "median_fixed_layers": "behind"}
    # a difference inside the margin (a tenth of top-k's median, and the top-k against M2 difference) is level
    level = got["contrasts"]["method@128 - topk@128"]["effect"]
    assert level["reading"]["median"] == "level" and level["margin"]["value"] >= 0.1 * got["conditions"]["topk@128"]["effect"]["median"]
    assert level["margin"]["topk_less_m2"] == pytest.approx(abs(got["contrasts"]["topk@128 - m2@128"]["effect"]["median"]["difference"]))
    assert got["contrasts"]["topk@128 - m2@128"]["effect"]["reading"]["median"] == "level"
    assert got["noise_floor"] == "topk@128 - m2@128"
    assert got["gate"]["passed"] and got["gate"]["interval_clear_of_zero"]
    # without M2 and the control: said, not guessed
    less = c2.readings({key: per[key] for key in ("topk@128", "method=topk@128")}, n_layers=6, draws=50)
    assert less["noise_floor"].startswith("missing") and less["gate"]["passed"] is None
    assert less["contrasts"]["method=topk@128 - topk@128"]["effect"]["margin"]["topk_less_m2"] is None
    # floors carried from elsewhere are used as given
    carried = c2.readings(per, n_layers=6, floors={field: 1e-9 for field in c2.FIELDS}, draws=10)
    assert carried["conditions"]["topk@128"]["effect"]["share_under_floor"] == 0.0


def test_the_gate_fails_when_the_control_is_not_below():
    per = {"topk@128": made_up(seed=1), "method@128": made_up(seed=6), "shuffled@128": made_up(seed=7, factor=2.0)}
    assert c2.readings(per, n_layers=6, draws=50)["gate"]["passed"] is False


def test_the_measure_runs_end_to_end_and_its_arrays_give_its_numbers_again(monkeypatch):
    model = MODELS[1]()
    arms = arms_of(model)
    arms["shuffled@128"] = arm_of(build(model, THRESHOLD), "shuffled@128")
    ctx = SimpleNamespace(seeds=(42,), split="discovery", quick=True, model=model, rows=lambda part: ROWS, arms=lambda seed: arms)
    monkeypatch.setattr(c2, "DRAWS", 20)
    monkeypatch.setattr(c2, "readings", lambda per, n_layers, floors=None, draws=20, real=c2.readings: real(per, n_layers, floors, draws))
    out = c2.run(ctx)
    arrays = out.pop("arrays")
    seed = out["by_seed"]["42"]
    assert seed["tokens"] == 24 and seed["batch_sizes"] == [24] and seed["first_position"] == 1
    assert arrays["42|context"].shape == (24,) and arrays["42|topk@128|effect"].shape == (24,)
    for name in ("layer", "neuron", "sign", "magnitude", "count", "effect", "own", "original", "resample"):
        assert f"42|method@128|{name}" in arrays
    per = c2.split_arrays(arrays, 42)
    assert set(per) == set(arms)
    again = c2.readings(per, int(arrays["42|n_layers"]), draws=20)
    assert again["conditions"] == seed["conditions"] and again["floor"] == seed["floor"]
    import json
    json.dumps(out)
