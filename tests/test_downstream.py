"""Gate 4's pilot: neuron masks scored with MIB's faithfulness metric."""

import pytest
import torch

from lsae.experiments import downstream as ds

from helpers import tiny_model, unsettled
from test_mask import make, thresholds


def synthetic_pairs(n=12, length=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    clean = torch.randint(0, 40, (n, length), generator=g)
    other = clean.clone()
    other[:, length // 2] = torch.randint(0, 40, (n,), generator=g)
    return [ds.Pairs(clean, other, torch.randint(0, 40, (n,), generator=g), torch.randint(0, 40, (n,), generator=g))]


def test_a_mask_that_keeps_every_neuron_is_fully_faithful_and_one_that_keeps_none_is_the_empty_circuit():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    m = thresholds(model)
    with torch.no_grad():
        m.threshold.fill_(0.0)
    assert ds.score(model, m, pairs)["faithfulness"] == pytest.approx(1.0, abs=1e-4)
    with torch.no_grad():
        m.threshold.fill_(1e9)
    out = ds.score(model, m, pairs)
    assert out["faithfulness"] == pytest.approx(0.0, abs=1e-4) and out["share"] == 0.0


def test_faithfulness_is_a_ratio_of_means():
    model = unsettled(tiny_model())
    out = ds.score(model, thresholds(model), synthetic_pairs())
    assert out["faithfulness"] == pytest.approx((out["m_circuit"] - out["m_empty"]) / (out["m_full"] - out["m_empty"]))


def test_the_common_scale_brings_the_share_kept_on_task_prompts_to_a_target():
    model = unsettled(tiny_model())
    m = thresholds(model)
    pairs = synthetic_pairs()
    scale = ds.solve_share(model, m, pairs, target=10.0)
    m.gate_scale = scale
    assert ds.score(model, m, pairs)["active"] == pytest.approx(10.0, rel=0.05)


def test_task_training_lowers_the_last_positions_kl_at_the_budget():
    from lsae.build import build_objective
    from lsae.config import ObjectiveSection

    model = unsettled(tiny_model())
    m = thresholds(model, active=20.0)
    pairs = synthetic_pairs(n=32)
    before = ds.last_position_kl(model, m, pairs)
    objective = build_objective(ObjectiveSection.model_validate({"terms": [{
        "count": "active", "target": 12.0, "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
        "controller": {"kind": "pi", "step_size": 0.1, "proportional_gain": 1.0, "initial": 0.0}}]}))
    log = ds.train_task_mask(model, m, objective, pairs, steps=150, batch=16, lr=0.05, seed=0)
    assert log[-1]["active"] < 16.0
    m.gate_scale = ds.solve_share(model, m, pairs, target=log[0]["active"])
    assert ds.last_position_kl(model, m, pairs) < before


def test_the_pilot_says_yes_only_for_a_monotone_curve_that_ends_at_the_model_and_a_control_that_gains_less():
    curve = [(0.02, 0.3), (0.05, 0.5), (0.1, 0.7), (0.3, 0.9), (0.5, 0.95)]
    assert ds.pilot_answer(curve, 1.0, [0.6, 0.6, 0.6], [0.1, 0.1, 0.1])["answer"] == "yes"
    assert ds.pilot_answer(curve[:2] + [(0.1, 0.4)] + curve[3:], 1.0, [0.6] * 3, [0.1] * 3)["answer"] == "no"
    assert ds.pilot_answer(curve, 1.0, [0.6] * 3, [0.4] * 3)["answer"] == "no"
    assert ds.pilot_answer(curve, 0.97, [0.6] * 3, [0.1] * 3)["answer"] == "no"


# ------------------------------------------------------------------ stage C's design check (one-run plan of 24 Nov)


def test_a_fixed_circuit_has_the_same_size_on_both_axes_and_a_per_token_mask_uses_more_distinct_neurons():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    keep = torch.zeros(2, 32, dtype=torch.bool)
    keep[0, :5] = True
    keep[1, :3] = True
    fixed = ds.static_score(model, keep, pairs)
    assert fixed["active"] == 8.0 and fixed["distinct"] == 8
    m = make(model, kind="topk_layer", k=[4, 4])
    m.prepare([p.clean for p in pairs])
    assert ds.distinct_neurons(model, m, pairs) > 8      # 8 a token, but not the same 8 on every token


def test_a_fixed_circuit_of_every_neuron_is_the_model_and_of_none_is_the_empty_circuit():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    assert ds.static_score(model, torch.ones(2, 32, dtype=torch.bool), pairs)["faithfulness"] == pytest.approx(1.0, abs=1e-5)
    assert ds.static_score(model, torch.zeros(2, 32, dtype=torch.bool), pairs)["faithfulness"] == pytest.approx(0.0, abs=1e-5)


def test_task_attribution_is_one_score_a_neuron_from_the_answers_logit_difference():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    scores = ds.task_attribution(model, pairs)
    assert scores.shape == (2, 32) and bool((scores >= 0).all()) and float(scores.sum()) > 0
    same = [ds.Pairs(p.clean, p.clean, p.right, p.wrong) for p in pairs]      # no difference to the counterfactual: no score
    assert float(ds.task_attribution(model, same).sum()) == 0.0
    keep = ds.top_neurons(scores, 8)
    assert keep.shape == (2, 32) and int(keep.sum()) == 8


def test_neurons_used_on_at_least_half_of_the_prompts_are_counted_by_prompt_not_by_token():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    everything = thresholds(model)
    with torch.no_grad():
        everything.threshold.fill_(0.0)
    assert ds.neurons_by_prompt_share(model, everything, pairs, share=0.5) == 64      # every neuron on every prompt
    m = make(model, kind="topk_layer", k=[4, 4])
    m.prepare([p.clean for p in pairs])
    half, any_ = ds.neurons_by_prompt_share(model, m, pairs, share=0.5), ds.distinct_neurons(model, m, pairs)
    assert 0 <= half <= any_ and ds.neurons_by_prompt_share(model, m, pairs, share=1e-9) == any_


# ------------------------------------------------------------------ the per-prompt attribution baseline (25 Nov, item 4)


def test_a_per_prompt_baseline_of_every_neuron_is_the_model_and_its_size_is_per_token():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    for per in ("neurons", "pairs"):
        everything = ds.prompt_attribution_score(model, pairs, 64, per)
        assert everything["faithfulness"] == pytest.approx(1.0, abs=1e-4) and everything["active"] == pytest.approx(64.0)
        some = ds.prompt_attribution_score(model, pairs, 8, per)
        assert some["active"] == pytest.approx(8.0) and some["distinct_all"] <= some["distinct_half"] <= some["distinct"]
    assert ds.prompt_attribution_score(model, pairs, 8, "neurons")["distinct"] >= 8


def test_a_per_prompt_baseline_keeps_the_pairs_with_the_highest_attribution_on_that_prompt():
    model = unsettled(tiny_model())
    pairs = synthetic_pairs()
    for index in range(3):
        one = ds.Pairs(pairs[0].clean[index:index + 1], pairs[0].counterfactual[index:index + 1],
                       pairs[0].right[index:index + 1], pairs[0].wrong[index:index + 1])
        scores = ds.task_attribution(model, [one])                      # on one prompt: that prompt's attribution
        keep, _ = ds.prompt_keep(model, one, 4, "neurons")
        assert bool((keep[0, 0] == ds.top_neurons(scores, 4)).all()) and bool((keep[0] == keep[0, :1]).all())
        by_pair, _ = ds.prompt_keep(model, one, 4, "pairs")
        assert int(by_pair[0, 1:].sum()) == 4 * (one.clean.shape[1] - 1) and not bool(by_pair[0, 0].any())
        assert not bool((by_pair[0, 1:] == by_pair[0, 1:2]).all())      # not the same neurons at every position
    with pytest.raises(ValueError):
        ds.prompt_keep(model, pairs[0], 4, "tokens")
