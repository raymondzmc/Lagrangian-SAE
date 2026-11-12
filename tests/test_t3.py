"""T3's arms as configs, and its reading rules as functions (experiments.md, T3)."""

import math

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
    assert term.controller.model_dump() == {"kind": "pi", "step_size": 0.03, "proportional_gain": 0.3, "initial": 0.0,
                                            "signed": False}                    # one-sided: the multiplier stays at or above zero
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


# ------------------------------------------------------------------ from finished runs to the report's numbers


def finished(arm, budget, seed, active, kl, per_layer=None, coefficient=None):
    objective = {} if coefficient is None else {"active": {"target": float(budget), "final": coefficient,
                                                            "mean_last_10pct": coefficient, "frac_at_zero": 0.0}}
    return {"run": f"t3-{arm}-K{budget}-s{seed}", "test": "t3", "arm": arm, "seed": seed, "objective": objective,
            "eval": {"active": float(active), "kl": kl, "ce_delta": kl * 0.9, "top1_agreement": 0.7,
                     "active_per_layer": per_layer or [active / 12] * 12}}


def some_runs():
    """A uniform baseline whose KL is 200 / size, so 2.0 at the budget of 100, and three arms beside it."""
    runs = [finished("topk-uniform", size, seed, size, 200 / size) for size in (90, 100, 110) for seed in (42, 0, 1)]
    for seed, active, kl in ((42, 100, 1.0), (0, 100, 1.2), (1, 95, 1.0)):
        runs.append(finished("M-dual", 100, seed, active, kl, per_layer=[20.0] + [active - 20.0] + [0.0] * 10, coefficient=0.5))
        runs.append(finished("topk-pooled", 100, seed, 100, 1.9))
    runs.append(finished("M-fixed-x0.5", 100, 42, 110, 0.9))
    runs.append(finished("M-fixed-x2", 100, 42, 90, 1.2))
    runs.append(finished("M-pilot-eta0.1-lr0.1", 100, 42, 100, 0.1))   # a pilot is not part of the reading
    return runs


def test_every_arm_is_set_against_the_uniform_baseline_of_its_own_seed_at_its_own_sparsity():
    report = t3.read(some_runs())
    rows = {(r["budget"], r["arm"]): r for r in report["rows"]}
    assert set(rows) == {(100, "M-dual"), (100, "topk-pooled"), (100, "topk-uniform"), (100, "M-fixed-x0.5"), (100, "M-fixed-x2")}
    learned = rows[100, "M-dual"]
    assert learned["seeds"] == [42, 0, 1] and learned["active"] == [100.0, 100.0, 95.0]
    # at 95 active neurons the uniform baseline's KL is 200 / 95
    assert learned["improvement"] == pytest.approx([0.5, 0.4, 1 - 1.0 / (200 / 95)])
    assert rows[100, "topk-uniform"]["improvement"] == pytest.approx([0.0, 0.0, 0.0])
    assert report["table"] == {100: {"M-dual": learned["improvement"], "topk-pooled": pytest.approx([0.05] * 3)}}


def test_the_fixed_coefficient_sweep_is_read_at_the_multipliers_own_sparsity():
    (row,) = t3.read(some_runs())["fixed"]
    assert (row["budget"], row["seed"], row["dual_kl"]) == (100, 42, 1.0)
    # between its runs at 90 (KL 1.2) and 110 (KL 0.9), in log count and log KL
    weight = (math.log(100) - math.log(90)) / (math.log(110) - math.log(90))
    assert row["fixed_kl"] == pytest.approx(math.exp(math.log(1.2) + weight * (math.log(0.9) - math.log(1.2))))
    assert row["how"] == "interpolated"
    assert row["fixed_improvement"] == pytest.approx(1 - row["fixed_kl"] / 2.0)


def test_a_sweep_that_does_not_bracket_the_multiplier_is_read_at_its_closest_run_and_says_so():
    runs = [r for r in some_runs() if r["arm"] != "M-fixed-x0.5"]
    (row,) = t3.read(runs)["fixed"]
    assert row["fixed_kl"] == 1.2 and row["how"] == "closest run, at 90 active; the multiplier's sparsity is not bracketed"
    assert row["fixed_improvement"] == pytest.approx(1 - 1.2 / (200 / 90))     # against uniform at that run's sparsity


def test_the_report_carries_the_learned_allocation_and_each_seeds_multiplier():
    report = t3.read(some_runs())
    assert report["allocation"][100][:3] == pytest.approx([20.0, (80 + 80 + 75) / 3, 0.0])
    assert report["multiplier"][100] == pytest.approx([0.5, 0.5, 0.5])


def test_the_fixed_sweep_matches_the_multiplier_when_its_improvement_is_within_five_points():
    assert t3.fixed_verdict([{"budget": 100, "dual_improvement": 0.50, "fixed_improvement": 0.47},
                             {"budget": 100, "dual_improvement": 0.52, "fixed_improvement": 0.49}]) == {
        100: "matches the multiplier (3.0 points behind on average)"}
    assert t3.fixed_verdict([{"budget": 100, "dual_improvement": 0.50, "fixed_improvement": 0.40}]) == {
        100: "the multiplier is ahead by 10.0 points"}
    assert t3.fixed_verdict([{"budget": 100, "dual_improvement": 0.50, "fixed_improvement": 0.60}]) == {
        100: "the fixed coefficient is ahead by 10.0 points"}


# ------------------------------------------------------------------ two controls the plan does not have


def test_the_added_controls_are_the_two_top_k_baselines_ranked_by_what_a_neuron_writes():
    from test_t1_configs import differing

    uniform, contrib = t3.config("topk-uniform", 1848, 42), t3.config("topk-contrib", 1848, 42)
    assert differing(uniform, contrib) == {"run.name", "run.arm", "trainable.mask.score"}
    assert RunConfig.model_validate(contrib).trainable.mask.score == "contribution"
    pooled, pooled_contrib = t3.config("topk-pooled", 1848, 42), t3.config("topk-pooled-contrib", 1848, 42)
    assert differing(pooled, pooled_contrib) == {"run.name", "run.arm", "trainable.mask.score"}
    names = [c["run"]["name"] for c in t3.extra_configs()]
    assert len(names) == len(set(names)) == 18 and "t3-topk-pooled-contrib-K3684-s1" in names
    for c in t3.extra_configs():
        assert RunConfig.model_validate(c).n_steps == 0


def test_the_outcome_can_be_read_with_the_added_controls_beside_the_plans():
    learned = [[0.80, 0.81, 0.79]] * 3
    plan_only = table(learned, {"M-pct": [[0.0] * 3] * 3})
    assert t3.outcome(plan_only).startswith("3:")
    with_added = table(learned, {"M-pct": [[0.0] * 3] * 3, "topk-contrib": [[0.78, 0.78, 0.77]] * 3})
    assert t3.outcome(with_added).startswith("3:")                               # the plan's rule looks at the plan's controls
    verdict = t3.outcome(with_added, controls=t3.CONTROLS + t3.EXTRA_CONTROLS)
    assert verdict.startswith("2:") and "topk-contrib" in verdict


def test_the_added_controls_are_in_the_table_the_outcome_reads():
    runs = some_runs() + [finished("topk-contrib", 100, seed, 100, 1.5) for seed in (42, 0, 1)]
    assert t3.read(runs)["table"][100]["topk-contrib"] == pytest.approx([0.25, 0.25, 0.25])


# ------------------------------------------------------------------ the same test on a model with gated MLPs


def test_the_second_model_has_the_same_arms_at_the_same_shares_of_its_neurons():
    from test_t1_configs import differing

    q = t3.QWEN
    assert (q.model, q.n_layers, q.n_neurons) == ("Qwen/Qwen2.5-0.5B", 24, 4864)
    assert [k / (24 * 4864) for k in q.budgets] == pytest.approx([0.02, 0.05, 0.10], abs=0.001)
    assert all(k % 24 == 0 for k in q.budgets)
    uniform = RunConfig.model_validate(t3.config("topk-uniform", q.budgets[1], 42, setting=q))
    assert (uniform.run.name, uniform.run.test) == ("t3q-topk-uniform-K5832-s42", "t3q")
    assert uniform.model.name == "Qwen/Qwen2.5-0.5B" and uniform.trainable.mask.k == [243] * 24
    assert uniform.data.token_file.endswith("openwebtext-qwen2.5-c256-s42.npy") and uniform.data.token_sha256 == q.token_sha256
    # an arm differs between the two models only in what the model dictates
    gpt, qwen = t3.config("M-pct", 1848, 42), t3.config("M-pct", 5832, 42, setting=q)
    assert differing(gpt, qwen) == {"run.name", "run.test", "model.name", "data.token_file", "data.token_sha256",
                                    "data.train.1", "data.val.0", "data.val.1", "data.test.0", "data.test.1",
                                    "trainable.mask.initial_active", "trainable.calibration_batches", "eval.contexts"}
    assert differing(t3.config("M-pct", 1848, 42), t3.config("M-pct", 1848, 42, setting=t3.GPT2)) == set()
    names = [c["run"]["name"] for c in t3.static_configs(q)]
    assert len(names) == len(set(names)) == 48 and all(n.startswith("t3q-") for n in names)
    assert len(t3.extra_configs(q)) == 18 and len(t3.pilot_configs(q)) == len(t3.PILOTS)
    for c in t3.static_configs(q) + t3.extra_configs(q) + t3.pilot_configs(q):
        RunConfig.model_validate(c)


def test_the_second_model_trains_on_as_many_tokens_per_step_as_its_vocabulary_allows():
    q = t3.QWEN
    dual = RunConfig.model_validate(t3.config("M-dual", q.budgets[0], 0, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=q))
    assert dual.data.batch_contexts == 8 and dual.n_steps == 5000        # 8 contexts of 256 tokens: 10.2M tokens in all
    assert dual.data.train == (0, 40000) and dual.data.val == (40000, 41000) and dual.data.test == (41000, 43000)
    assert dual.eval.contexts == 800                                     # as many scored tokens as on GPT-2
    assert dual.trainable.calibration_batches == 16                      # likewise for the tokens thresholds start from
    assert RunConfig.model_validate(t3.config("M-pct", 1848, 42)).trainable.calibration_batches == 4
    pilot = RunConfig.model_validate(t3.pilot_configs(q)[0])
    assert pilot.n_steps == 1200 and pilot.eval.split == "val" and pilot.run.name.startswith("t3q-M-pilot-")


def test_runs_of_the_second_model_are_read_like_the_first():
    runs = [dict(r, run=r["run"].replace("t3-", "t3q-", 1), test="t3q") for r in some_runs()]
    report = t3.read(runs)
    assert report["table"][100]["M-dual"] == pytest.approx([0.5, 0.4, 1 - 1.0 / (200 / 95)])
    assert len(report["fixed"]) == 1
