"""T4's arms as configs: a cross-layer transcoder on GPT-2 small, four ways of setting its sparsity."""

import copy
import json
import math

import pytest

from lsae.config import RunConfig
from lsae.data.tokens import save_token_file
from lsae.experiments import t1, t4
from lsae.run import execute

from helpers import tiny_model, tiny_tokens, unsettled
from test_t1_configs import differing

ARMS = ("J-quad-x0.5", "J-quad-x1", "J-quad-x2", "J-dual", "PL-TopK", "CL-TopK")


def dual(k=10, seed=42, **extra):
    return t4.config("J-dual", k, seed, step_size=10.0, proportional_gain=100.0, **extra)


def test_the_transcoder_and_its_schedule_are_shared_by_every_arm():
    base = RunConfig.model_validate(t4.config("CL-TopK", 10, 42))
    assert base.trainable.kind == "clt" and base.trainable.n_latents == 4096 and base.trainable.cross_layer
    assert not base.trainable.bias and base.trainable.normalise.kind == "mean_norm_sqrt_d"
    assert base.data.token_sha256 == t1.TOKEN_SHA256 and base.site is None
    quarter = base.n_steps // 4
    assert base.trainable.activation.model_dump() == {"kind": "cross_layer_topk", "k": 120, "warmup_from": 1200,
                                                      "warmup_steps": quarter}
    for arm in ARMS:
        c = dual() if arm == "J-dual" else t4.config(arm, 10, 42)
        changed = differing(t4.config("CL-TopK", 10, 42), c)
        assert all(path.startswith(("run.", "trainable.activation", "trainable.aux", "objective.terms")) for path in changed), (arm, changed)


def test_the_jumprelu_baseline_is_the_published_one_with_the_quadratic_penalty_ramped_over_the_first_quarter():
    cfg = RunConfig.model_validate(t4.config("J-quad-x2", 10, 42))
    act = cfg.trainable.activation
    assert (act.kind, act.bandwidth) == ("jumprelu", 1.0) and act.initial_threshold == pytest.approx(math.exp(-3.5))
    assert cfg.trainable.aux.model_dump() == {"kind": "preact", "coefficient": 3e-6}
    (term,) = cfg.objective.terms
    assert (term.count, term.target, term.penalty.kind) == ("l0", 120.0, "quadratic_target")
    assert term.controller.model_dump() == {"kind": "ramp", "value": 10.0, "warmup_steps": cfg.n_steps // 4}
    assert RunConfig.model_validate(t4.config("J-quad-x1", 20, 0)).objective.terms[0].target == 240.0


def test_the_multiplier_arm_is_that_baseline_with_one_multiplier_on_the_total_in_place_of_the_penalty():
    quad, multiplier = t4.config("J-quad-x1", 10, 42), dual()
    assert differing(quad, multiplier) <= {"run.name", "run.arm", "objective.terms.0.penalty.kind", "objective.terms.0.penalty.rho",
                                           "objective.terms.0.controller.kind", "objective.terms.0.controller.value",
                                           "objective.terms.0.controller.warmup_steps", "objective.terms.0.controller.step_size",
                                           "objective.terms.0.controller.proportional_gain", "objective.terms.0.controller.initial",
                                           "objective.terms.0.target_warmup.start", "objective.terms.0.target_warmup.steps",
                                           "objective.terms.0.target_warmup.shape"}
    cfg = RunConfig.model_validate(multiplier)
    (term,) = cfg.objective.terms
    assert term.penalty.kind == "hinge" and term.controller.kind == "pi" and term.sense == "upper"
    # the budget starts where the transcoder starts, at half of its 12 x 4,096 latents, and falls by a constant factor per step
    assert term.target_warmup.model_dump() == {"start": 24576.0, "steps": cfg.n_steps // 4, "shape": "geometric"}
    with pytest.raises(ValueError, match="step"):
        t4.config("J-dual", 10, 42)


def test_the_top_k_arms_share_the_pooled_auxiliary_loss_and_differ_in_where_the_budget_is_spent():
    per_layer = RunConfig.model_validate(t4.config("PL-TopK", 20, 1))
    pooled = RunConfig.model_validate(t4.config("CL-TopK", 20, 1))
    assert per_layer.trainable.activation.kind == "layer_topk" and per_layer.trainable.activation.k == 20
    assert per_layer.trainable.activation.warmup_from == 200
    assert pooled.trainable.activation.k == 240
    assert per_layer.trainable.aux == pooled.trainable.aux
    assert pooled.trainable.aux.model_dump()["kind"] == "auxk" and pooled.trainable.aux.k == 240
    assert pooled.objective.terms == []


def test_static_configs_are_every_arm_that_needs_no_pilot():
    names = [c["run"]["name"] for c in t4.static_configs()]
    assert len(names) == len(set(names))
    assert "t4-J-quad-x0.5-k10-s42" in names and "t4-CL-TopK-k20-s1" in names and "t4-PL-TopK-k10-s42" in names
    assert not any("J-dual" in n for n in names)
    for c in t4.static_configs() + t4.pilot_configs():
        RunConfig.model_validate(c)


def test_the_multipliers_step_is_chosen_on_full_length_runs_of_one_cell_scored_on_the_validation_split():
    pilots = [RunConfig.model_validate(c) for c in t4.pilot_configs()]
    assert [p.run.name for p in pilots] == ["t4-J-dual-eta1-k10-s42", "t4-J-dual-eta10-k10-s42", "t4-J-dual-eta100-k10-s42"]
    final = RunConfig.model_validate(dual())
    for pilot in pilots:
        assert pilot.n_steps == final.n_steps == 25000 and pilot.eval.split == "val"
        assert differing(pilot.to_dict(), final.to_dict()) <= {
            "run.name", "run.arm", "eval.split", "objective.terms.0.controller.step_size",
            "objective.terms.0.controller.proportional_gain"}
        controller = pilot.objective.terms[0].controller
        assert controller.proportional_gain == 10 * controller.step_size


@pytest.mark.parametrize("arm", ARMS)
def test_every_arm_runs_through_the_loop_on_a_small_model(arm, tmp_path):
    c = dual() if arm == "J-dual" else t4.config(arm, 10, 42)
    c = json.loads(json.dumps(c))
    save_token_file(tmp_path / "tokens.npy", tiny_tokens(104), source={})
    c["run"].update({"out_dir": str(tmp_path / "runs"), "device": "cpu"})
    c["data"].update({"token_file": str(tmp_path / "tokens.npy"), "token_sha256": None, "train": [0, 80], "val": [80, 88], "test": [88, 104]})
    c["trainable"].update({"n_latents": 24, "dead_tokens": 100})
    c["trainable"]["normalise"]["batches"] = 2
    act = c["trainable"]["activation"]
    if act["kind"] != "jumprelu":                         # budgets sized for 2 layers of 24 latents
        act.update({"k": 2 if act["kind"] == "layer_topk" else 4, "warmup_from": 8 if act["kind"] == "cross_layer_topk" else 4, "warmup_steps": 5})
    if c["trainable"]["aux"]["kind"] == "auxk":
        c["trainable"]["aux"].update({"k": 4, "dead_tokens": 100})
    for term in c["objective"]["terms"]:
        term["target"] = 4.0
        if term["controller"]["kind"] == "ramp":
            term["controller"]["warmup_steps"] = 5
        if term.get("target_warmup"):
            term["target_warmup"].update({"start": 16.0, "steps": 5})
    c["optim"].update({"train_contexts": 80, "warmup_steps": 2})
    c["log"]["every_steps"] = 1
    c["eval"] = {"split": "test", "contexts": 16, "batch_contexts": 4, "spliced_loss": False}
    final = execute(RunConfig.model_validate(c), model=unsettled(tiny_model()))
    assert final["steps"] == 20 and math.isfinite(final["eval"]["fvu"]) and final["eval"]["l0"] > 0


# ------------------------------------------------------------------ choosing the multiplier's step


def pilot_run(root, eta, l0_tail, fvu, steps=25000):
    name = f"t4-J-dual-eta{eta:g}-k10-s42"
    (root / name).mkdir(parents=True)
    rows = [{"step": s, "l0": 5000.0} for s in range(0, steps // 2, 20)]
    rows += [{"step": steps // 2 + 20 * i, "l0": value} for i, value in enumerate(l0_tail)]
    (root / name / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (root / name / "final.json").write_text(json.dumps({"run": name, "steps": steps, "eval": {"fvu": fvu, "l0": l0_tail[-1]}}))


def test_no_step_is_chosen_until_every_candidate_has_finished(tmp_path):
    from lsae.experiments import t4_derive

    pilot_run(tmp_path, 1, [120.0] * 10, 0.30)
    pilot_run(tmp_path, 10, [120.0] * 10, 0.30)
    assert t4_derive.choose_step(tmp_path) == (None, [])
    assert t4_derive.dual_configs(tmp_path) == []


def test_the_step_chosen_holds_the_budget_without_oscillating_and_has_the_lowest_validation_error(tmp_path):
    from lsae.experiments import t4_derive

    pilot_run(tmp_path, 1, [150.0] * 10, 0.20)                      # the best error, but 25% over its budget
    pilot_run(tmp_path, 10, [119.0, 121.0] * 5, 0.31)               # on budget and steady
    pilot_run(tmp_path, 100, [100.0, 140.0] * 5, 0.30)              # on budget on average, swinging by a sixth
    chosen, notes = t4_derive.choose_step(tmp_path)
    assert chosen == {"step_size": 10.0, "proportional_gain": 100.0}
    assert "eta1: off by 25.0%" in notes[0] and "eta100: off by 0.0%, oscillation 16.7%" in notes[0]
    configs = t4_derive.dual_configs(tmp_path)
    assert [c["run"]["name"] for c in configs] == [f"t4-J-dual-k{k}-s{seed}" for k in (10, 20) for seed in (42, 0, 1)]
    for c in configs:
        controller = RunConfig.model_validate(c).objective.terms[0].controller
        assert (controller.step_size, controller.proportional_gain) == (10.0, 100.0)
        assert c["eval"]["split"] == "test"


def test_between_two_steady_candidates_the_lower_validation_error_wins(tmp_path):
    from lsae.experiments import t4_derive

    pilot_run(tmp_path, 1, [121.0] * 10, 0.33)
    pilot_run(tmp_path, 10, [119.0, 121.0] * 5, 0.31)
    pilot_run(tmp_path, 100, [120.0] * 10, 0.32)
    assert t4_derive.choose_step(tmp_path)[0]["step_size"] == 10.0


def test_when_no_candidate_holds_the_budget_nothing_is_chosen_and_the_note_says_so(tmp_path):
    from lsae.experiments import t4_derive

    for eta, level in ((1, 150.0), (10, 130.0), (100, 90.0)):
        pilot_run(tmp_path, eta, [level] * 10, 0.3)
    chosen, notes = t4_derive.choose_step(tmp_path)
    assert chosen is None and "no candidate" in notes[0] and "eta10: off by 8.3%" in notes[0]
    assert t4_derive.dual_configs(tmp_path) == []


# ------------------------------------------------------------------ reading the outcome


def arms(quad, dual=None, cl_fvu=(0.30, 0.31, 0.29), dual_fvu=(0.30, 0.31, 0.29), dual_dead=(0.01, 0.01, 0.01)):
    """One budget's arms: ``quad`` maps a coefficient arm to its off-by values, one per seed."""
    out = {name: {"off_by": list(values), "fvu": [0.4] * len(values), "dead": [0.0] * len(values)} for name, values in quad.items()}
    out["CL-TopK"] = {"off_by": [0.0] * len(cl_fvu), "fvu": list(cl_fvu), "dead": [0.02] * len(cl_fvu)}
    if dual is not None:
        out["J-dual"] = {"off_by": list(dual), "fvu": list(dual_fvu), "dead": list(dual_dead)}
    return out


MISSES = {"J-quad-x0.5": [0.60], "J-quad-x1": [0.30, 0.34, 0.31], "J-quad-x2": [0.15]}


def test_off_by_is_the_relative_distance_of_the_final_count_from_the_budget():
    assert t4.off_by(132.0, 120) == pytest.approx(0.10) and t4.off_by(108.0, 120) == pytest.approx(0.10)


def test_the_miss_is_reproduced_and_removed_when_every_coefficient_is_over_ten_percent_off_and_the_multiplier_under_two():
    lines = t4.outcome(arms(MISSES, dual=[0.004, 0.011, 0.007]))
    assert lines[0].startswith("holds:") and len(lines) == 1


def test_one_seed_of_the_multiplier_two_percent_off_means_the_controller_needs_work_whatever_the_baseline_did():
    lines = t4.outcome(arms(MISSES, dual=[0.004, 0.025, 0.007]))
    assert lines[0].startswith("the controller needs work:") and "2.5%" in lines[0]


def test_a_baseline_within_three_percent_at_every_coefficient_is_a_miss_not_reproduced():
    lines = t4.outcome(arms({"J-quad-x0.5": [0.02], "J-quad-x1": [0.01, 0.03, 0.02], "J-quad-x2": [0.01]}, dual=[0.004] * 3))
    assert lines[0].startswith("not reproduced:")


def test_a_baseline_within_three_percent_at_some_coefficients_only_leaves_one_run_instead_of_a_sweep():
    lines = t4.outcome(arms({"J-quad-x0.5": [0.30], "J-quad-x1": [0.08, 0.09, 0.07], "J-quad-x2": [0.02]}, dual=[0.004] * 3))
    assert lines[0].startswith("a sweep can hit the target:") and "J-quad-x2" in lines[0]
    # a coefficient counts as within 3% only if every one of its seeds is
    lines = t4.outcome(arms({"J-quad-x0.5": [0.30], "J-quad-x1": [0.02, 0.05, 0.02], "J-quad-x2": [0.12]}, dual=[0.004] * 3))
    assert lines[0].startswith("partial:")


def test_between_three_and_ten_percent_is_partial():
    lines = t4.outcome(arms({"J-quad-x0.5": [0.30], "J-quad-x1": [0.08, 0.09, 0.07], "J-quad-x2": [0.05]}, dual=[0.004] * 3))
    assert lines[0].startswith("partial:") and "5.0% to 30.0%" in lines[0]


def test_without_the_multiplier_arm_the_baselines_reading_is_given_and_marked_as_waiting():
    lines = t4.outcome(arms(MISSES))
    assert lines[0].startswith("J-quad is more than 10% off at every coefficient") and "J-dual has not finished" in lines[0]


def test_hitting_the_budget_is_not_enough_when_the_error_is_worse_than_cross_layer_top_k_by_more_than_the_spread():
    worse = t4.outcome(arms(MISSES, dual=[0.004] * 3, dual_fvu=(0.36, 0.35, 0.37)))
    assert worse[0].startswith("holds:") and worse[1].startswith("hitting the budget is not enough:") and "error" in worse[1]
    close = t4.outcome(arms(MISSES, dual=[0.004] * 3, dual_fvu=(0.31, 0.32, 0.30)))      # 0.01 worse, spread 0.02
    assert len(close) == 1
    dead = t4.outcome(arms(MISSES, dual=[0.004] * 3, dual_dead=(0.12, 0.15, 0.11)))
    assert dead[1].startswith("hitting the budget is not enough:") and "dead" in dead[1]


def finished_run(root, arm, k, seed, l0, fvu, dead_logged, test="t4", multiplier=None):
    name = f"t4-{arm}-k{k}-s{seed}"
    (root / name).mkdir(parents=True)
    rows = [{"step": 0, "l0": 20000.0, "fvu": 1.0}, {"step": 20, "l0": l0 * 2, "fvu": 0.5, "dead_frac": 0.5},
            {"step": 40, "l0": l0 + 2, "fvu": fvu, "dead_frac": dead_logged}]
    (root / name / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    objective = {} if multiplier is None else {"l0": {"target": 12.0 * k, "final": multiplier, "mean_last_10pct": multiplier}}
    (root / name / "final.json").write_text(json.dumps({
        "run": name, "test": test, "arm": arm, "seed": seed, "steps": 41, "objective": objective,
        "eval": {"l0": l0, "fvu": fvu, "dead_frac": 0.4, "l0_per_layer": [l0 / 12] * 12, "fvu_per_layer": [fvu] * 12}}))


def test_reading_takes_each_arms_runs_in_seed_order_with_the_dead_share_from_the_training_log(tmp_path):
    for seed, l0 in ((1, 121.0), (42, 132.0), (0, 119.0)):
        finished_run(tmp_path, "J-dual", 10, seed, l0, 0.30 + seed / 1000, 0.03, multiplier=800.0)
    finished_run(tmp_path, "CL-TopK", 10, 42, 120.0, 0.28, 0.01)
    finished_run(tmp_path, "CL-TopK", 20, 42, 240.0, 0.20, 0.01)
    finished_run(tmp_path, "J-dual-eta10", 10, 42, 120.0, 0.3, 0.0)           # a candidate is not an arm
    finished_run(tmp_path, "time-CL-TopK", 10, 42, 120.0, 0.8, 0.0, test="t4-timing")
    report = t4.read(tmp_path)
    assert set(report) == {10, 20} and set(report[10]) == {"J-dual", "CL-TopK"}
    dual = report[10]["J-dual"]
    assert dual["seeds"] == [42, 0, 1] and dual["l0"] == [132.0, 119.0, 121.0]
    assert dual["off_by"] == pytest.approx([0.10, 1 / 120, 1 / 120])
    assert dual["dead"] == [0.03] * 3 and dual["never_fired"] == [0.4] * 3      # 8.2M tokens without firing; and the test split
    assert dual["multiplier"] == [800.0] * 3 and report[10]["CL-TopK"]["multiplier"] == [None]
    assert dual["l0_per_layer"][0] == pytest.approx([11.0, 119 / 12, 121 / 12])


# ------------------------------------------------------------------ the multiplier that holds the budget from both sides


def test_the_two_sided_arm_is_the_multiplier_arm_with_a_signed_multiplier_on_the_distance_itself():
    one_sided = dual()
    two_sided = t4.config("J-dual-eq", 10, 42, step_size=10.0, proportional_gain=100.0)
    assert differing(one_sided, two_sided) == {"run.name", "run.arm", "objective.terms.0.penalty.kind",
                                               "objective.terms.0.penalty.rho", "objective.terms.0.controller.signed"}
    (term,) = RunConfig.model_validate(two_sided).objective.terms
    assert term.penalty.kind == "relative" and term.controller.signed and term.target_warmup.shape == "geometric"


def test_its_step_is_chosen_among_its_own_full_length_candidates_one_decade_up(tmp_path):
    from lsae.experiments import t4_derive

    pilots = [RunConfig.model_validate(c) for c in t4.pilot_configs("J-dual-eq")]
    assert [p.run.name for p in pilots] == [f"t4-J-dual-eq-eta{eta}-k10-s42" for eta in (10, 100, 1000)]
    assert all(p.n_steps == 25000 and p.eval.split == "val" and p.objective.terms[0].controller.signed for p in pilots)
    assert [RunConfig.model_validate(c).run.name for c in t4.pilot_configs()] == [
        f"t4-J-dual-eta{eta}-k10-s42" for eta in (1, 10, 100)]                       # the first arm's are unchanged

    def candidate(arm, eta, tail, fvu):
        name = f"t4-{arm}-eta{eta:g}-k10-s42"
        (tmp_path / name).mkdir(parents=True)
        rows = [{"step": 12500 + 20 * i, "l0": value} for i, value in enumerate(tail)]
        (tmp_path / name / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (tmp_path / name / "final.json").write_text(json.dumps({"run": name, "steps": 25000, "eval": {"fvu": fvu}}))

    for eta in (1, 10, 100):
        candidate("J-dual", eta, [100.0] * 10, 0.3)                                  # the one-sided arm: all 17% under
    for eta, level in ((10, 110.0), (100, 120.5), (1000, 119.0)):
        candidate("J-dual-eq", eta, [level] * 10, 0.3 + eta / 1e5)
    assert t4_derive.choose_step(tmp_path)[0] is None
    chosen, notes = t4_derive.choose_step(tmp_path, "J-dual-eq")
    assert chosen == {"step_size": 100.0, "proportional_gain": 1000.0} and "J-dual-eq" in notes[0]
    assert t4_derive.dual_configs(tmp_path) == []
    names = [c["run"]["name"] for c in t4_derive.dual_configs(tmp_path, "J-dual-eq")]
    assert names == [f"t4-J-dual-eq-k{k}-s{seed}" for k in (10, 20) for seed in (42, 0, 1)]


def test_the_outcome_can_be_read_for_either_multiplier_arm():
    both = arms(MISSES, dual=[0.20, 0.25, 0.18])
    both["J-dual-eq"] = {"off_by": [0.004, 0.006, 0.011], "fvu": [0.30, 0.31, 0.29], "dead": [0.01] * 3}
    assert t4.outcome(both)[0].startswith("the controller needs work:")
    lines = t4.outcome(both, multiplier="J-dual-eq")
    assert lines[0].startswith("holds:") and "J-dual-eq is at most 1.1% off" in lines[0]
