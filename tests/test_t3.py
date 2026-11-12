"""T3's arms as configs, and its reading rules as functions (experiments.md, T3)."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import t1, t3


def test_budgets_are_about_two_five_and_ten_percent_of_the_neurons_and_divide_by_the_layers():
    assert [k / (12 * 3072) for k in t3.BUDGETS] == pytest.approx([0.02, 0.05, 0.10], abs=0.001)
    assert all(k % 12 == 0 for k in t3.BUDGETS)


def test_the_learned_mask_has_one_uncapped_multiplier_on_the_total_and_starts_at_its_budget():
    cfg = RunConfig.model_validate(t3.config("M-dual", 1848, 0, step_size=0.03, proportional_gain=0.3, lr=0.01))
    assert cfg.site is None and cfg.trainable.kind == "neuron_mask"
    assert cfg.trainable.mask.kind == "threshold" and cfg.trainable.mask.initial_active == 1848.0
    (term,) = cfg.objective.terms
    assert (term.count, term.target, term.sense, term.penalty.kind, term.penalty.rho) == ("active", 1848.0, "upper", "hinge", 0.0)
    assert term.controller.model_dump() == {"kind": "pi", "step_size": 0.03, "proportional_gain": 0.3, "initial": 0.0}
    assert cfg.data.order_seed == 0 and cfg.data.token_sha256 == t1.TOKEN_SHA256
    tokens = cfg.n_steps * cfg.data.batch_contexts * 1023
    assert 10e6 <= tokens <= 50e6


def test_untrained_arms_have_no_steps_and_no_objective():
    names = set()
    for c in t3.static_configs():
        cfg = RunConfig.model_validate(c)
        names.add(cfg.run.name)
        assert cfg.n_steps == 0 and cfg.objective.terms == [] and cfg.run.test == "t3"
    assert "t3-topk-uniform-K732-s42" in names and "t3-M-pct-K3684-s1" in names and "t3-topk-pooled-K1848-s0" in names
    uniform = RunConfig.model_validate(t3.config("topk-uniform", 732, 42))
    assert uniform.trainable.mask.k == [61] * 12
    assert RunConfig.model_validate(t3.config("topk-pooled", 732, 42)).trainable.mask.k == 732
    assert RunConfig.model_validate(t3.config("M-pct", 732, 42)).trainable.mask.initial_active == 732.0


def test_the_uniform_baseline_is_also_run_either_side_of_each_budget_for_interpolation():
    sizes = sorted({sum(RunConfig.model_validate(c).trainable.mask.k) for c in t3.static_configs()
                    if c["run"]["arm"].startswith("topk-uniform")})
    for budget in t3.BUDGETS:
        below, above = [s for s in sizes if s < budget], [s for s in sizes if s > budget]
        assert below and above and max(below) >= 0.9 * budget and min(above) <= 1.1 * budget


def test_derived_arms_take_their_values_as_arguments():
    fixed = RunConfig.model_validate(t3.config("M-fixed-x2", 732, 42, coefficient=1e-3, lr=0.01))
    (term,) = fixed.objective.terms
    assert term.penalty.kind == "linear" and term.controller.model_dump() == {"kind": "fixed", "value": 1e-3}
    realloc = RunConfig.model_validate(t3.config("topk-realloc", 732, 42, per_layer=[10] * 11 + [622]))
    assert realloc.trainable.mask.k == [10] * 11 + [622] and realloc.n_steps == 0
    with pytest.raises(ValueError, match="per-layer"):
        t3.config("topk-realloc", 732, 42)


def test_a_learned_allocation_is_rounded_to_whole_neurons_that_still_sum_to_its_total():
    assert t3.round_allocation([10.3, 20.5, 30.2], total=61) == [10, 21, 30]
    assert sum(t3.round_allocation([100.6] * 12, total=1207)) == 1207


# ------------------------------------------------------------------ reading rules


def test_uniform_kl_is_interpolated_in_log_count_at_an_arms_own_sparsity():
    curve = [(660, 0.50), (732, 0.40), (804, 0.32)]
    assert t3.uniform_kl_at(curve, 732) == pytest.approx(0.40)
    middle = t3.uniform_kl_at(curve, 767)
    assert 0.32 < middle < 0.40
    with pytest.raises(ValueError, match="outside"):
        t3.uniform_kl_at(curve, 900)


def test_improvement_is_the_relative_reduction_in_kl_against_uniform_at_equal_sparsity():
    curve = [(660, 0.50), (732, 0.40), (804, 0.32)]
    assert t3.improvement(kl=0.30, active=732, uniform_curve=curve) == pytest.approx(0.25)


def table(learned, controls):
    """Improvements per budget: learned is a list over seeds; controls maps a name to a list over seeds."""
    return {budget: {"M-dual": learned[i], **{name: values[i] for name, values in controls.items()}}
            for i, budget in enumerate(t3.BUDGETS)}


def test_rule_1_under_ten_percent_everywhere_drops_the_candidate():
    t = table([[0.05, 0.08, 0.12]] * 3, {"M-pct": [[0.0] * 3] * 3})   # one seed above 10% is not "in all three seeds"
    assert t3.outcome(t).startswith("1:")


def test_rule_2_an_untrained_control_within_five_points_means_no_training_is_needed():
    t = table([[0.30, 0.31, 0.29]] * 3, {"M-pct": [[0.28, 0.28, 0.27]] * 3, "topk-pooled": [[0.05] * 3] * 3})
    verdict = t3.outcome(t)
    assert verdict.startswith("2:") and "M-pct" in verdict


def test_rule_3_a_clear_gain_needs_25_percent_and_ten_points_over_every_control_at_two_budgets():
    clear = [[0.40, 0.42, 0.41], [0.35, 0.36, 0.37], [0.12, 0.13, 0.11]]
    controls = {"M-pct": [[0.20] * 3, [0.15] * 3, [0.01] * 3], "topk-pooled": [[0.10] * 3] * 3}
    assert t3.outcome(table(clear, controls)).startswith("3:")
    only_one = [[0.40, 0.42, 0.41], [0.20, 0.21, 0.22], [0.12, 0.13, 0.11]]
    assert t3.outcome(table(only_one, controls)).startswith("4:")


def test_rule_4_is_everything_else():
    t = table([[0.15, 0.16, 0.17]] * 3, {"M-pct": [[0.02] * 3] * 3})
    assert t3.outcome(t).startswith("4:")


def test_dropped_neurons_take_their_mean_in_every_arm_except_the_one_kept_to_show_what_zeroing_does():
    for c in t3.static_configs() + t3.pilot_configs():
        expected = "zero" if c["run"]["arm"] == "topk-uniform-zero" else "mean"
        assert RunConfig.model_validate(c).trainable.off_value == expected, c["run"]["name"]
    zero = [c["run"]["name"] for c in t3.static_configs() if c["run"]["arm"] == "topk-uniform-zero"]
    assert sorted(zero) == ["t3-topk-uniform-zero-K1848-s42", "t3-topk-uniform-zero-K3684-s42", "t3-topk-uniform-zero-K732-s42"]
