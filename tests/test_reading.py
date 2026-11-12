"""The rules T1 is read by (experiments.md), and the configs derived from finished runs."""

import json
import math

import pytest

from lsae.config import RunConfig
from lsae.experiments import derive
from lsae.experiments.reading import compare, interpolate_at_target, on_target, summarise


# ------------------------------------------------------------------ reading rules


def test_on_target_means_within_three_percent_of_k():
    assert on_target(16.4, 16) and on_target(15.6, 16)
    assert not on_target(16.6, 16) and not on_target(15.4, 16)


def test_a_beats_x_needs_every_seed_and_a_mean_margin_of_half_a_point():
    a = {42: 0.900, 0: 0.898, 1: 0.902}
    assert compare(a, {42: 0.890, 0: 0.891, 1: 0.893}) == "A beats X"
    assert compare(a, {42: 0.898, 0: 0.896, 1: 0.899}) == "X matches A"       # all positive, mean 0.0023
    assert compare(a, {42: 0.910, 0: 0.908, 1: 0.912}) == "X beats A"


def test_two_seeds_of_three_is_not_established():
    a = {42: 0.900, 0: 0.900, 1: 0.900}
    verdict = compare(a, {42: 0.880, 0: 0.885, 1: 0.910})  # A ahead in two seeds, behind in one
    assert verdict.startswith("not established")
    assert compare(a, {42: 0.899, 0: 0.901, 1: 0.899}) == "X matches A"       # mixed signs, tiny differences


def test_for_a_loss_lower_is_better():
    a = {42: 0.10, 0: 0.11, 1: 0.10}
    assert compare(a, {42: 0.12, 0: 0.13, 1: 0.12}, higher_is_better=False, margin=0.005) == "A beats X"


def test_comparison_needs_the_same_seeds_on_both_sides():
    with pytest.raises(ValueError, match="seeds"):
        compare({42: 0.9, 0: 0.9}, {42: 0.9, 1: 0.9})


def test_swept_arms_are_interpolated_in_log_l0_between_the_runs_either_side():
    points = [(8.0, 0.80), (32.0, 0.90), (64.0, 0.93)]
    assert interpolate_at_target(points, 16.0) == pytest.approx(0.85)   # halfway in log2 between 8 and 32
    assert interpolate_at_target(points, 32.0) == pytest.approx(0.90)
    assert interpolate_at_target(points, 128.0) is None                 # not bracketed


def _final(arm, k, seed, l0, ev, ce_delta, coef=None, cap=0.0, zero=0.0):
    objective = {} if coef is None else {"l0": {"target": float(k), "final": coef, "mean_last_10pct": coef,
                                                "frac_at_cap": cap, "frac_at_zero": zero, "steps": 100}}
    return {"run": f"t1-{arm}-k{k}-s{seed}", "test": "t1", "arm": arm, "seed": seed, "objective": objective,
            "eval": {"l0": l0, "explained_variance": ev, "ce_delta": ce_delta, "ce_recovered": 0.9,
                     "dead_frac": 0.01, "dense_frac": 0.0}}


def test_summary_rows_are_per_arm_and_budget_with_mean_and_spread():
    finals = [_final("A", 16, s, l0, ev, 0.1, coef=0.7) for s, l0, ev in ((42, 16.1, 0.90), (0, 16.2, 0.91), (1, 15.9, 0.89))]
    finals += [_final("TopK", 16, 42, 16.0, 0.86, 0.2)]
    rows = {(r["arm"], r["k"]): r for r in summarise(finals)}
    a = rows[("A", 16)]
    assert a["seeds"] == 3 and a["on_target"] == 3
    assert a["ev_mean"] == pytest.approx(0.90) and a["ev_sd"] == pytest.approx(0.01)
    assert a["coef_final_mean"] == pytest.approx(0.7)
    assert rows[("TopK", 16)]["seeds"] == 1 and rows[("TopK", 16)]["coef_final_mean"] is None


# ------------------------------------------------------- configs from finished runs


def _write_run(root, final, rows=()):
    run_dir = root / final["run"]
    run_dir.mkdir(parents=True)
    (run_dir / "final.json").write_text(json.dumps(final))
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_arm_b_holds_the_hinge_at_arm_as_late_multiplier(tmp_path):
    _write_run(tmp_path, _final("A", 16, 42, 16.1, 0.9, 0.1, coef=0.73))
    configs, notes = derive.from_runs(tmp_path)
    b = RunConfig.model_validate(next(c for c in configs if c["run"]["name"] == "t1-B-k16-s42"))
    assert b.objective.terms[0].controller.value == pytest.approx(0.73)
    assert not any("B" in n and "cap" in n for n in notes)


def test_arm_d_starts_from_bs_coefficient_over_k_with_one_value_either_side(tmp_path):
    _write_run(tmp_path, _final("A", 16, 42, 16.1, 0.9, 0.1, coef=0.8))
    configs, _ = derive.from_runs(tmp_path)
    values = {c["run"]["arm"]: c["objective"]["terms"][0]["controller"]["value"]
              for c in configs if c["run"]["arm"].startswith("D-")}
    assert values == pytest.approx({"D-lo": 0.025, "D-mid": 0.05, "D-hi": 0.1})


def test_a_multiplier_at_its_cap_or_at_zero_is_reported_as_a_finding(tmp_path):
    _write_run(tmp_path, _final("A", 16, 42, 16.1, 0.9, 0.1, coef=5.0, cap=0.8))
    _write_run(tmp_path, _final("A", 64, 42, 60.0, 0.9, 0.1, coef=0.0, zero=0.9))
    _, notes = derive.from_runs(tmp_path)
    assert any("k16-s42" in n and "cap" in n for n in notes)
    assert any("k64-s42" in n and "zero" in n for n in notes)


def test_nothing_is_derived_for_an_arm_a_run_that_has_not_finished(tmp_path):
    configs, notes = derive.from_runs(tmp_path)
    assert configs == [] and notes == []


def test_the_pi_gain_is_the_pilot_that_meets_the_budget_with_least_oscillation(tmp_path):
    def pilot(arm, l0_values):
        rows = [{"step": i, "l0": v} for i, v in enumerate(l0_values)]
        _write_run(tmp_path, _final(arm, 16, 42, l0_values[-1], 0.9, 0.1, coef=0.5), rows)

    pilot("E-pilot-kp1", [16, 20, 12, 20, 12, 20, 12, 20, 12])     # on budget on average, oscillating
    pilot("E-pilot-kp10", [16, 16.1, 15.9, 16.1, 15.9, 16.1, 15.9, 16.1, 15.9])
    pilot("E-pilot-kp100", [16, 18, 18, 18, 18, 18, 18, 18, 18])   # steady but 12% over
    configs, notes = derive.from_runs(tmp_path)
    e = [c for c in configs if c["run"]["arm"] == "E" and "k16" in c["run"]["name"]]
    assert {c["run"]["seed"] for c in e} == {42, 0, 1}
    assert all(c["objective"]["terms"][0]["controller"]["proportional_gain"] == pytest.approx(10 * 0.16) for c in e)
    assert any("E" in n and "kp10" in n for n in notes)


def test_a_swept_family_enters_comparisons_by_interpolation_at_k():
    from lsae.experiments.reading import family_value

    members = [_final("C-x0.5", 16, 42, 8.0, 0.80, 0.3), _final("C-x1", 16, 42, 32.0, 0.90, 0.1)]
    value, how = family_value(members, 16, "explained_variance")
    assert value == pytest.approx(0.85) and how == "interpolated"
    value, how = family_value(members[:1], 16, "explained_variance")
    assert value == 0.80 and how.startswith("closest run")


def test_a_logged_quantity_is_read_at_shares_of_the_way_through_training():
    from lsae.experiments.reading import at_fractions

    rows = [{"step": step, "l0": 100.0 - step, "coef": step / 10} for step in range(0, 100, 20)] + [{"step": 99, "l0": 1.0}]
    assert at_fractions(rows, "l0", [0.0, 0.5, 1.0]) == [100.0, 60.0, 1.0]      # the logged step nearest each share
    assert at_fractions(rows, "coef", [0.2, 1.0]) == [2.0, None]                # None where the nearest row lacks it


# ------------------------------------------------------------------ from verdicts to the plan's outcome


def test_where_the_two_measures_disagree_the_spliced_loss_decides_and_the_disagreement_is_kept():
    from lsae.experiments.reading import decisive

    assert decisive("A beats X", "A beats X") == ("A beats X", False)
    assert decisive("X matches A", "A beats X") == ("A beats X", True)
    assert decisive("A beats X", "X matches A") == ("X matches A", True)


def outcome(verdicts, **kwargs):
    from lsae.experiments.reading import t1_outcome

    return t1_outcome({arm: (v, False) for arm, v in verdicts.items()}, **kwargs)


def test_the_gain_fails_when_the_fixed_hinge_and_both_penalties_match_or_beat_the_method():
    lines = outcome({"B": "X matches A", "C": "X matches A", "D": "X beats A"})
    assert lines[0].startswith("fails:") and "contribution 2 is dropped" in lines[0]


def test_the_gain_holds_when_the_method_beats_all_three():
    assert outcome({"B": "A beats X", "C": "A beats X", "D": "A beats X"})[0].startswith("holds:")


def test_a_hinge_at_the_right_coefficient_is_what_wins_when_only_the_fixed_hinge_matches():
    lines = outcome({"B": "X matches A", "C": "A beats X", "D": "A beats X"})
    assert lines[0].startswith("weaker:") and "no path effect" in lines[0]


def test_a_split_among_seeds_asks_for_two_more_seeds_of_the_arms_concerned():
    lines = outcome({"B": "not established: A is ahead in 2 of 3 seeds; run two more seeds of both", "C": "A beats X", "D": "A beats X"})
    asked = lines[0].split("(")[0]                                     # before the summary of every arm
    assert asked.startswith("not established: B split the seeds") and "C" not in asked and "D" not in asked


def test_any_other_pattern_is_mixed_and_says_what_each_arm_did():
    lines = outcome({"B": "A beats X", "C": "X matches A", "D": "A beats X"})
    assert lines[0].startswith("mixed:") and "C matches" in lines[0]
    assert outcome({"B": "A beats X", "C": "A beats X"})[0].startswith("incomplete:")       # no D runs yet


def test_the_side_rules_are_added_whatever_the_main_one_says():
    main = {"B": "A beats X", "C": "A beats X", "D": "A beats X"}
    lines = outcome({**main, "A-rho0": "X matches A", "C-nocal": "A beats X"}, cap_share=0.7)
    text = " | ".join(lines)
    assert "at its cap for 70% of steps" in text and "treat E as the method" in text
    assert "\"augmented\" comes out of the name" in text
    assert "initialisation" not in text                                 # that needs calibrated C to match A
    lines = outcome({"B": "X matches A", "C": "X matches A", "D": "X matches A", "C-nocal": "A beats X"}, cap_share=0.02)
    assert any("the gain is initialisation" in line for line in lines) and not any("cap" in line for line in lines)
    disagreed = {"B": ("A beats X", True), "C": ("A beats X", False), "D": ("A beats X", False)}
    from lsae.experiments.reading import t1_outcome
    assert any("disagreed" in line and "B" in line for line in t1_outcome(disagreed))


# ------------------------------------------------------------------ a penalty sweep that has to bracket its target


def test_a_fourth_linear_penalty_is_derived_when_the_first_three_all_end_on_one_side_of_the_target(tmp_path):
    _write_run(tmp_path, _final("A", 16, 42, 16.1, 0.9, 0.1, coef=0.8))
    # coefficient 0.025 gives L0 14, 0.1 gives 7: L0 falls by half when the coefficient quadruples
    _write_run(tmp_path, _final("D-lo", 16, 42, 14.0, 0.88, 0.12, coef=0.025))
    _write_run(tmp_path, _final("D-hi", 16, 42, 7.0, 0.80, 0.30, coef=0.1))
    extra, notes = derive.bracketing(tmp_path)
    (config,) = extra
    assert config["run"]["name"] == "t1-D-xlo-k16-s42"
    # aimed 10% past the target, at 17.6, on the line through the two runs nearest it in log-log
    slope = math.log(7.0 / 14.0) / math.log(0.1 / 0.025)
    expected = 0.025 * (17.6 / 14.0) ** (1 / slope)
    assert config["objective"]["terms"][0]["controller"]["value"] == pytest.approx(expected) and expected < 0.025
    assert RunConfig.model_validate(config).objective.terms[0].penalty.kind == "linear"
    assert "D k16-s42" in notes[0] and "below" in notes[0]


def test_no_fourth_penalty_when_the_target_is_already_bracketed_or_too_few_runs_have_finished(tmp_path):
    _write_run(tmp_path, _final("D-lo", 16, 42, 18.0, 0.88, 0.12, coef=0.025))
    assert derive.bracketing(tmp_path) == ([], [])                        # one run: no slope to go by
    _write_run(tmp_path, _final("D-hi", 16, 42, 7.0, 0.80, 0.30, coef=0.1))
    assert derive.bracketing(tmp_path) == ([], [])                        # 18 and 7 are either side of 16


def test_the_fourth_penalty_goes_above_when_every_run_ended_over_the_target(tmp_path):
    _write_run(tmp_path, _final("D-lo", 64, 0, 100.0, 0.9, 0.1, coef=0.01))
    _write_run(tmp_path, _final("D-mid", 64, 0, 80.0, 0.9, 0.1, coef=0.02))
    (config,), _ = derive.bracketing(tmp_path)
    assert config["run"]["name"] == "t1-D-xhi-k64-s0"
    assert config["objective"]["terms"][0]["controller"]["value"] > 0.02
