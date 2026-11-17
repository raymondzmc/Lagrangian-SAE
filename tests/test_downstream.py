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
