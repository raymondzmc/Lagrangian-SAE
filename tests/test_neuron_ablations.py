"""Gate 2 of the plan of 2026-11-17: the ablations of the learned mask."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import neuron_ablations as ab
from lsae.experiments import neurons

from test_neurons import scored
from test_screen import differing

T3 = {f"t3-M-dual-K{k}-s42": {"objective": {"active": {"mean_last_10pct": 0.37}}} for k in ab.KS}


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


def test_gate_2s_static_runs_validate_and_differ_from_the_learned_mask_only_where_they_say():
    runs = by_name(ab.configs(T3))
    assert len(runs) == 2 * 3 * 4 + 2 * 2 + 2
    for c in runs.values():
        RunConfig.model_validate(c)
    full = neurons.config("M-dual", neurons.GPT2, 11064, 42)
    layer = neurons.config("M-layer", neurons.GPT2, 11064, 42)
    assert differing(layer, full) == {"run.name", "run.arm", "trainable.mask.per"}
    per = runs["ng-M-dual-perlayer-K1848-s0"]["objective"]["terms"]
    assert [t["count"] for t in per] == [f"active_l{i}" for i in range(12)] and {t["target"] for t in per} == {154.0}
    assert runs["ng-M-fixed-x4-K3684-s42"]["objective"]["terms"][0]["controller"] == {"kind": "fixed", "value": pytest.approx(4 * 0.37 / 3684)}
    hc = runs["ng-HC-static-lr0.8-K1848-s42"]
    assert hc["trainable"]["mask"] == {"kind": "hard_concrete", "initial_active": 1848.0, "initial_log_alpha": 10.0}
    assert hc["optim"]["lr"] == 0.8 and hc["objective"]["terms"][0]["target_warmup"] == {"start": 36864.0, "steps": 2000}
    assert runs["ng-M-dual-zero-K1848-s1"]["trainable"]["off_value"] == "zero"


def test_the_interpolated_coefficient_lands_between_the_two_sweep_points_either_side_of_k():
    sweep = [(1.0, 4000.0), (2.0, 2000.0), (4.0, 1000.0)]            # count halves as the coefficient doubles
    assert ab.interpolated_coefficient(sweep, 2828) == pytest.approx(2 ** 0.5, rel=1e-3)
    assert ab.interpolated_coefficient(sweep, 5000) is None


def ablation_finals(full, ablation_kl):
    out = []
    for k in ab.KS:
        out += [scored("ng", "M-dual", k, s, full) for s in neurons.SEEDS]
        for arm in ab.ABLATIONS:
            out += [scored("ng", arm, k, s, ablation_kl.get(arm, 1.0)) for s in neurons.SEEDS]
    return out


def test_an_ablation_within_fifteen_percent_at_both_budgets_stops_the_direction_only_if_it_is_one_that_can():
    finals = ablation_finals(0.5, {"M-layer": 0.55, "M-dual-perlayer": 0.52})
    reading = ab.reading(finals)
    assert reading["stops"] == ["M-layer"]                              # the per-layer multiplier cannot stop it
    assert ab.within(finals, "HC-static", 1848) is False
    assert ab.reading([f for f in finals if f["run"] != "ng-HC-static-K3684-s1"])["stops"] is None


# ------------------------------------------------------------------ the final run matrix: the same grid on Qwen2.5-0.5B


def test_the_ablation_grid_repeats_on_qwen_at_five_and_ten_percent_with_t3s_qwen_sweep_seed():
    t3q = {f"t3q-M-dual-K{k}-s0": {"objective": {"active": {"mean_last_10pct": 0.55}}} for k in ab.QWEN_KS}
    runs = by_name(ab.configs(t3q, ab.QWEN))
    assert ab.QWEN_KS == (5832, 11664)
    assert len(runs) == 2 * 3 * 4 + 2 * 2 + 2
    assert "nq-M-layer-K5832-s1" in runs and "nq-M-fixed-x4-K11664-s0" in runs and "nq-HC-static-lr0.8-K5832-s42" in runs
    assert runs["nq-M-fixed-x0.25-K5832-s0"]["objective"]["terms"][0]["controller"]["value"] == pytest.approx(0.25 * 0.55 / 5832)
    for c in runs.values():
        RunConfig.model_validate(c)
    assert ab.configs(T3) == ab.configs(T3, ab.GPT2)                    # GPT-2's grid is as it was
