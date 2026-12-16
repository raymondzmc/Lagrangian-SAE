"""C7 of the interpretability search (plans/2026-12-15-interpretability-search-ledger.md): the two per-unit values on
the tiny models, and the measure end to end on a context made by hand."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lsae.data.fused import forward
from lsae.experiments.interp import pool, stats
from lsae.experiments.interp.measures import c7_output_coherence as c7

from helpers import tiny_gated_model, tiny_model, tiny_tokens, unsettled
from test_interp_harness import THRESHOLD, TOPK, arm_of, build

MODELS = (lambda: unsettled(tiny_model()), lambda: unsettled(tiny_gated_model()))
ROWS = tiny_tokens(32, seed=11)
UNITS = np.array([[0, 3, 0], [0, 3, 1], [1, 7, 0], [1, 30, 1], [1, 7, 0]])
PROMPT = torch.tensor([[5, 9, 2, 14]])


def baseline_of(model) -> torch.Tensor:
    return build(model, THRESHOLD).baseline.detach().clone()


@pytest.mark.parametrize("make", MODELS)
def test_concentration_is_the_share_of_the_centred_squared_logits_on_the_top_25_and_the_same_for_both_sides(make):
    model = make()
    read = c7.logit_lens(model, UNITS)
    layer, neuron = 1, 7
    logits = (model.blocks[layer].mlp.W_out[neuron] * model.ln_final.w) @ model.W_U
    centred = (logits - logits.mean()).pow(2)
    assert read["concentration"][2] == pytest.approx(float(centred.sort(descending=True).values[:25].sum() / centred.sum()), rel=1e-5)
    assert read["top_token"][2] == int(logits.argmax())
    assert read["concentration"][0] == pytest.approx(read["concentration"][1], rel=1e-9)     # a neuron's two sides
    below = (model.blocks[0].mlp.W_out[3] * model.ln_final.w) @ model.W_U
    assert read["top_token"][0] == int(below.argmax()) and read["top_token"][1] == int(below.argmin())
    assert np.all((read["concentration"] > 25 / model.cfg.d_vocab) & (read["concentration"] <= 1))


def test_a_neuron_that_writes_one_tokens_direction_is_more_concentrated_than_the_rest(monkeypatch):
    model = unsettled(tiny_model())
    monkeypatch.setattr(c7, "TOP", 1)       # the tiny vocabulary is not much larger than 25
    with torch.no_grad():
        # the direction that, after the final scale and the unembedding, is closest to raising token 17 alone
        target = torch.zeros(model.cfg.d_vocab)
        target[17] = 1.0
        solved = torch.linalg.lstsq((model.ln_final.w[:, None] * model.W_U).T, target[:, None]).solution[:, 0]
        model.blocks[1].mlp.W_out[5] = solved
    units = np.array([[1, n, 0] for n in range(32)])
    read = c7.logit_lens(model, units)
    assert read["top_token"][5] == 17
    assert read["concentration"][5] == read["concentration"].max()


@pytest.mark.parametrize("make", MODELS)
def test_the_deviation_is_the_99th_percentile_over_the_tokens_on_the_units_side(make):
    model = make()
    baseline = baseline_of(model)
    read = c7.deviation_percentile(model, ROWS, baseline, UNITS[:4], first=1, batch_contexts=8)
    acts = torch.cat([forward(model, torch.from_numpy(ROWS[i:i + 8].astype(np.int64)), capture={(0, "mlp_post"), (1, "mlp_post")}).captured[l, "mlp_post"]
                      for l in (0, 1) for i in range(0, 32, 8)]).reshape(2, 32, ROWS.shape[1], -1)[:, :, 1:]
    for index, (layer, neuron, sign) in enumerate(UNITS[:4].tolist()):
        difference = (acts[layer, :, :, neuron] - baseline[layer, neuron]).flatten().double().numpy()
        on_side = difference[difference < 0] * -1 if sign else difference[difference >= 0]
        assert read["tokens_on_side"][index] == len(on_side)
        assert read["deviation"][index] == pytest.approx(np.quantile(on_side, 0.99), rel=1e-5)
        assert read["deviation"][index] > 0
    assert read["tokens_on_side"][0] + read["tokens_on_side"][1] == 32 * (ROWS.shape[1] - 1) == read["tokens"]


@pytest.mark.parametrize("make", MODELS)
def test_the_output_score_is_the_gain_in_rank_times_probability_of_the_top_token_with_the_unit_set_at_the_last_position(make):
    model = make()
    baseline = baseline_of(model)
    deviation = np.array([0.5, 0.25, 0.4, np.nan, 0.4])
    top = c7.logit_lens(model, UNITS)["top_token"]
    read = c7.output_scores(model, PROMPT, baseline, UNITS, deviation, top, chunk=2)
    clean = forward(model, PROMPT).logits[0, -1].double()

    def value(logits, token):
        return (1 - float((logits > logits[token]).sum()) / len(logits)) * float(logits.softmax(-1)[token])

    for index, (layer, neuron, sign) in enumerate(UNITS.tolist()):
        if index == 3:
            assert np.isnan(read["output_score"][index])          # no token on its side: no deviation, no score
            continue

        def edit(at, acts):
            if at == layer:
                acts = acts.clone()
                acts[0, -1, neuron] = baseline[layer, neuron] + (-1 if sign else 1) * 10 * deviation[index]
            return acts

        steered = forward(model, PROMPT, mlp_post=edit).logits[0, -1].double()
        assert read["output_score"][index] == pytest.approx(value(steered, top[index]) - value(clean, top[index]), abs=1e-7)
        assert read["clean_probability"][index] == pytest.approx(float(clean.softmax(-1)[top[index]]), rel=1e-5)
    assert read["output_score"][2] == read["output_score"][4]      # the same unit drawn twice
    # a unit left at ten times no deviation from where the prompt already has it gains nothing
    last = forward(model, PROMPT, capture={(1, "mlp_post")}).captured[1, "mlp_post"][0, -1, 7]
    still = baseline.clone()
    still[1, 7] = last
    none = c7.output_scores(model, PROMPT, still, UNITS[2:3], np.array([0.0]), top[2:3])
    assert none["output_score"][0] == pytest.approx(0.0, abs=1e-7)


def test_a_neuron_that_writes_its_top_token_gains_and_the_final_layers_gain_grows_with_the_push():
    model = unsettled(tiny_model())
    with torch.no_grad():
        model.blocks[1].mlp.W_out[5] = 3.0 * model.W_U[:, 17] / model.W_U[:, 17].norm()
    units = np.array([[1, 5, 0]])
    top = c7.logit_lens(model, units)["top_token"]
    baseline = baseline_of(model)
    small = c7.output_scores(model, PROMPT, baseline, units, np.array([0.05]), top)["output_score"][0]
    large = c7.output_scores(model, PROMPT, baseline, units, np.array([1.0]), top)["output_score"][0]
    assert large > small and large > 0


def test_the_random_set_is_a_uniform_sample_of_distinct_units():
    units = c7.random_units(28, 3072)
    assert units.shape == (2000, 3) and len(np.unique(units, axis=0)) == 2000
    assert units[:, 0].max() < 28 and units[:, 1].max() < 3072 and set(units[:, 2]) == {0, 1}
    assert 20 < np.bincount(units[:, 0], minlength=28).min() and abs(units[:, 2].mean() - 0.5) < 0.05
    assert c7.random_units(2, 32).shape == (128, 3)                # never more than there are
    assert np.array_equal(units, c7.random_units(28, 3072))


def context(model, quick=True):
    method, topk = arm_of(build(model, THRESHOLD), "method@128"), arm_of(build(model, TOPK), "topk@128")
    other = build(model, THRESHOLD)
    with torch.no_grad():
        other.threshold.mul_(torch.linspace(0.6, 1.6, other.n_neurons))
    arms = {"method@128": method, "topk@128": topk, "method=topk@128": arm_of(other, "method=topk@128"),
            "shuffled@128": arm_of(build(model, THRESHOLD), "shuffled@128")}
    usages = {key: pool.usage(arm, ROWS, 8)["counts"] for key, arm in arms.items()}
    drawn = pool.draw({key: usages[key] for key in ("method@128", "topk@128", "method=topk@128")}, 24, seed=1)
    ctx = SimpleNamespace(model=model, quick=quick, seeds=(42,), batch_contexts=8, pool=drawn, usages={"42": usages},
                          arms=lambda seed: arms, rows=lambda part: ROWS,
                          unit_usage=lambda seed, key: pool.usage_of(usages[key], drawn["units"]))
    return ctx, usages, drawn


@pytest.mark.parametrize("make", MODELS)
def test_the_measure_runs_end_to_end_and_every_number_can_be_recomputed_from_its_arrays(make, monkeypatch):
    model = make()
    monkeypatch.setattr(c7, "prompt_tokens", lambda model: PROMPT)
    ctx, usages, drawn = context(model)
    out = c7.run(ctx)
    arrays = out["arrays"]
    assert out["random_units"] == 128 and out["pool_draws"] == 48 and out["explain_tokens"] == 32 * (ROWS.shape[1] - 1)
    assert out["conditions_present"] == sorted(usages)
    units, q = arrays["units"], arrays["q"]
    for part in c7.PARTS:
        read = out["seeds"]["42"][part]
        score = arrays[f"pool|{part}"]
        assert score.shape == (48,) and arrays[f"random|{part}"].shape == (128,)
        for key in usages:
            usage = arrays[f"usage|42|{key}"]
            assert np.array_equal(usage, pool.usage_of(usages[key], units))
            again = stats.estimates(score, usage, q, units[:, 0])
            for name in ("usage_weighted", "uniform_over_units", "fixed_layer_weights", "without_top_1pct_by_usage", "effective_units"):
                assert read["conditions"][key][name] == pytest.approx(again[name], nan_ok=True)
        pair = read["equal_kl"]["method=topk@128 - topk@128"]
        for estimate in c7.ESTIMATES:
            again = stats.paired(score, score, arrays["usage|42|method=topk@128"], arrays["usage|42|topk@128"], q, units[:, 0], estimate, 200)
            assert pair[estimate]["difference"] == pytest.approx(again["difference"])
            assert pair[estimate]["low"] <= pair[estimate]["difference"] <= pair[estimate]["high"]
            assert pair[estimate]["margin"] == pytest.approx(0.05 * abs(read["conditions"]["topk@128"][estimate]))
            assert pair[estimate]["reading"] in ("ahead", "behind", "level")
        assert "draws_left_out" in pair["without_top_1pct"]
        assert list(read["equal_count"]) == ["method@128 - topk@128"]
        assert read["noise_floor_topk_less_m2"].startswith("missing")
        gate = read["gate"]
        assert set(gate["shuffled_not_above_method"]) == set(c7.ESTIMATES)
        random = arrays[f"random|{part}"]
        assert gate["random"]["mean"] == pytest.approx(np.nanmean(random))
        less = gate["conditions_less_random"]["method@128"]["usage_weighted"]
        assert less["difference"] == pytest.approx(read["conditions"]["method@128"]["usage_weighted"] - np.nanmean(random))
    # the values belong to the unit: a unit drawn twice has one value, and the random set covers every unit of a tiny model
    every = {tuple(u): i for i, u in enumerate(arrays["random_units"].tolist())}
    for i, unit in enumerate(units.tolist()):
        for name in ("concentration", "output_score", "deviation"):
            assert arrays[f"pool|{name}"][i] == pytest.approx(arrays[f"random|{name}"][every[tuple(unit)]], nan_ok=True)


def test_two_conditions_with_the_same_usage_do_not_differ_and_one_that_uses_higher_scoring_units_is_ahead():
    generator = np.random.default_rng(0)
    n = 600
    units = np.stack([np.repeat(np.arange(6), 100), generator.integers(0, 3000, n), generator.integers(0, 2, n)], axis=1)
    q = np.full(n, 1 / 6000)
    score = generator.random(n)
    usage = generator.integers(1, 50, n).astype(float)
    leaning = usage * (1 + 4 * score)                      # used more where the score is higher
    values = {"concentration": score, "output_score": score * 0.1}
    random_set = np.stack([np.repeat(np.arange(6), 50), np.arange(300), np.zeros(300, dtype=np.int64)], axis=1)
    random_values = {"concentration": generator.random(300) * 0.5, "output_score": generator.random(300) * 0.05}
    usages = {"topk@128": usage, "method=topk@128": leaning, "m2@128": usage.copy(), "method@128": leaning, "shuffled@128": usage,
              "method=m2@128": leaning}
    read = c7.summarise(values, random_values, units, random_set, q, usages, draws=300)["concentration"]
    ahead = read["equal_kl"]["method=topk@128 - topk@128"]
    assert ahead["usage_weighted"]["reading"] == "ahead" and ahead["fixed_layer_weights"]["reading"] == "ahead"
    floor = read["noise_floor_topk_less_m2"]
    assert floor["usage_weighted"]["difference"] == 0 and floor["usage_weighted"]["reading"] == "level"
    assert read["gate"]["shuffled_not_above_method"] == {"usage_weighted": True, "fixed_layer_weights": True}
    assert read["gate"]["random_below_every_condition_beyond_the_interval"]["usage_weighted"]
    assert read["gate"]["shuffled_less_method"]["usage_weighted"]["reading"] == "behind"
