"""Stage 2 of the plan of 2026-11-14: the runs that test the global threshold's controller, and how they are read."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import controller, screen

from test_screen import differing


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


def steps(c):
    return c["optim"]["train_contexts"] // c["data"]["batch_contexts"]


ALL = by_name(controller.configs())


def test_the_stage_has_the_runs_the_plan_lists_and_the_ones_it_needs_beside_them():
    assert len(controller.diagnostic_configs()) == 6 + 24 + 12
    assert len(controller.new_controller_configs()) == 18 + 6
    assert len(controller.sensitivity_configs()) == 12
    assert len(controller.reference_configs()) == 18 + 6   # BatchTopK in every cell; the warm start at 32 contexts
    assert len(ALL) == 42 + 24 + 12 + 24
    for name, c in ALL.items():
        cfg = RunConfig.model_validate(c)
        assert name == f"c2-{cfg.run.arm}-k{c['trainable']['activation'].get('k') or int(c['objective']['terms'][0]['target'])}-s{cfg.run.seed}"
        assert cfg.run.test == "controller" and cfg.run.device == "cuda" and cfg.data.activation_cache is None


def test_every_run_is_scored_a_second_time_with_its_count_matched_on_the_validation_rows():
    for c in ALL.values():
        k = c["trainable"]["activation"].get("k") or c["objective"]["terms"][0]["target"]
        assert c["eval"]["matched"] == {"target_l0": float(k), "split": "val", "contexts": 2000, "tolerance": 0.001}
        assert c["data"]["val"] == [296000, 298000] and c["data"]["train"] == [0, 296000]


@pytest.mark.parametrize("contexts", controller.BATCHES)
def test_the_new_controller_differs_from_batchtopk_in_its_gate_only(contexts):
    ours, theirs = ALL[f"c2-gthr-v2-b{contexts}-k16-s0"], ALL[f"c2-BatchTopK-b{contexts}-k16-s0"]
    assert differing(ours, theirs) <= {"run.name", "run.arm", "trainable.activation.kind", "trainable.activation.threshold_momentum",
                                       "trainable.activation.threshold_start_step", "trainable.activation.initial_threshold",
                                       "trainable.activation.normalised", "trainable.activation.hand_over"}
    activation = ours["trainable"]["activation"]
    assert activation["normalised"] == {"gain": 0.2} and "step_size" not in activation
    assert activation["hand_over"] == {"steps": round(0.1 * steps(ours))}
    assert steps(ours) == 296000 // contexts and ours["log"]["every_steps"] == 1


def test_the_gain_and_the_memories_are_per_step_at_every_batch_size():
    cfg = RunConfig.model_validate(ALL["c2-gthr-v2-b8-k64-s1"])
    step = cfg.trainable.activation.normalised
    assert (step.gain, step.elasticity_decay, step.probe, step.elasticity_clamp) == (0.2, 0.99, 1.05, (0.5, 50.0))
    assert cfg.trainable.activation.hand_over.decay == 0.99


def test_the_sensitivity_runs_change_the_gain_alone():
    for gain in (0.05, 0.5):
        other = ALL[f"c2-gthr-v2-c{gain}-b32-k16-s42"]
        assert differing(other, ALL["c2-gthr-v2-b32-k16-s42"]) == {"run.name", "run.arm", "trainable.activation.normalised.gain"}
        assert other["trainable"]["activation"]["normalised"]["gain"] == gain


def test_the_normalised_step_without_a_hand_over_starts_at_the_first_batchs_cut():
    c = ALL["c2-gthr-A-cut-b128-k16-s42"]
    assert differing(c, ALL["c2-gthr-v2-b128-k16-s42"]) == {"run.name", "run.arm", "trainable.activation.hand_over",
                                                           "trainable.activation.start_at_first_cut"}
    assert c["trainable"]["activation"]["start_at_first_cut"] is True


def test_the_fixed_step_is_run_at_128_contexts_at_its_size_per_step():
    c = ALL["c2-gthr-0.03-perstep-b128-k16-s42"]
    original = by_name(screen.batch_configs())["scG-gthr-0.03-b128-k16-s42"]
    assert original["trainable"]["activation"]["step_size"] == pytest.approx(0.12)
    assert c["trainable"]["activation"]["step_size"] == 0.03
    assert differing(c, original) <= {"run.name", "run.arm", "run.test", "trainable.activation.step_size", "log.every_steps", "eval.matched"}


@pytest.mark.parametrize("arm, original", [("BatchTopK", "scG-BatchTopK-b128-k16-s0"), ("gthr-0.03", "scG-gthr-0.03-b128-k16-s0")])
@pytest.mark.parametrize("contexts", [8, 32])
def test_the_short_runs_are_the_128_context_run_step_for_step_at_a_smaller_batch(arm, original, contexts):
    short, at_128 = ALL[f"c2-{arm}-short-b{contexts}-k16-s0"], by_name(screen.batch_configs())[original]
    assert steps(short) == steps(at_128) == 2312
    assert differing(short, at_128) <= {"run.name", "run.arm", "run.test", "data.batch_contexts", "optim.train_contexts",
                                        "trainable.aux.dead_tokens", "log.every_steps", "eval.matched"}
    # a latent counts as dead after the same number of steps without firing
    assert short["trainable"]["aux"]["dead_tokens"] == round(at_128["trainable"]["aux"]["dead_tokens"] * contexts / 128)


@pytest.mark.parametrize("contexts", [8, 32, 128])
def test_the_warm_start_keeps_its_lengths_in_tokens_at_every_batch_size(contexts):
    c = ALL[f"c2-warm-10+bw-0.03-b{contexts}-k16-s0"]
    at_32 = screen.scaled(screen.config("warm-10+bw-0.03", 16, 0), tokens=screen.LONG)
    ratio = 32 / contexts
    assert steps(c) == round(steps(at_32) * ratio) or steps(c) == 296000 // contexts
    warm, warm_32 = c["trainable"]["activation"]["warm_start"], at_32["trainable"]["activation"]["warm_start"]
    assert warm["steps"] == round(warm_32["steps"] * ratio) and warm["threshold_momentum"] == pytest.approx(0.99 ** (1 / ratio))
    controller_, controller_32 = c["objective"]["terms"][0]["controller"], at_32["objective"]["terms"][0]["controller"]
    assert controller_["step_size"] == pytest.approx(controller_32["step_size"] / ratio)
    assert controller_["ema_momentum"] == pytest.approx(controller_32["ema_momentum"] ** (1 / ratio))
    assert c["optim"]["warmup_steps"] == round(at_32["optim"]["warmup_steps"] * ratio)
    assert c["trainable"]["activation"]["bandwidth"] == 0.03 and c["optim"]["lr"] == at_32["optim"]["lr"]


def test_refactoring_the_batch_scaling_left_the_sweeps_configs_as_they_were():
    c = by_name(screen.batch_configs())["scG-BatchTopK-b8-k64-s1"]
    assert c["optim"]["warmup_steps"] == round(333 * 1.85) * 4 and c["log"]["every_steps"] == 80
    assert c["trainable"]["activation"]["threshold_momentum"] == pytest.approx(0.99 ** 0.25)
    assert by_name(screen.batch_configs())["scG-gthr-0.03-b8-k16-s1"]["trainable"]["activation"]["step_size"] == pytest.approx(0.0075)


# ------------------------------------------------------------------------------------- reading


def final(arm, k, seed, ev, loss, l0=None, matched_l0=None):
    scored = {"explained_variance": ev, "ce_delta": loss, "l0": matched_l0 if matched_l0 is not None else float(k)}
    return {"run": f"c2-{arm}-k{k}-s{seed}", "arm": arm, "seed": seed, "test": "controller",
            "eval": {**scored, "l0": l0 if l0 is not None else float(k)}, "eval_matched": scored}


def cell(arm, k, evs, losses, l0s=None):
    l0s = l0s or [float(k)] * 3
    return [final(arm, k, seed, ev, loss, l0) for seed, ev, loss, l0 in zip((42, 0, 1), evs, losses, l0s)]


def test_a_candidate_is_within_the_margins_when_its_mean_deficit_is_inside_both():
    reference = cell("BatchTopK-b32", 16, [0.830, 0.829, 0.831], [0.30, 0.31, 0.32])
    inside = cell("gthr-v2-b32", 16, [0.826, 0.825, 0.827], [0.31, 0.32, 0.33])
    row = controller.against(reference + inside, "gthr-v2-b32", "BatchTopK-b32", 16)
    assert row["d_ev"] == pytest.approx(-0.004) and row["d_loss_share"] == pytest.approx(0.01 / 0.31)
    assert row["within"] and not row["lead"] and row["standing"] == "within both margins"


def test_a_deficit_past_either_margin_is_outside_and_a_lead_needs_every_seed_past_the_margin():
    reference = cell("BatchTopK-b32", 16, [0.830, 0.829, 0.831], [0.30, 0.31, 0.32])
    behind_ev = cell("gthr-v2-b32", 16, [0.824, 0.823, 0.825], [0.30, 0.31, 0.32])
    behind_loss = cell("gthr-v2-b8", 16, [0.830, 0.829, 0.831], [0.32, 0.33, 0.34])
    ahead = cell("gthr-v2-b128", 16, [0.836, 0.835, 0.837], [0.30, 0.31, 0.32])
    ahead_but_one = cell("gthr-A-cut-b128", 16, [0.840, 0.839, 0.8315], [0.30, 0.31, 0.32])
    finals = reference + behind_ev + behind_loss + ahead + ahead_but_one
    assert controller.against(finals, "gthr-v2-b32", "BatchTopK-b32", 16)["standing"] == "outside the margin on explained variance"
    assert controller.against(finals, "gthr-v2-b8", "BatchTopK-b32", 16)["standing"] == "outside the margin on loss increase"
    assert controller.against(finals, "gthr-v2-b128", "BatchTopK-b32", 16)["standing"] == "leads on explained variance in every seed"
    assert controller.against(finals, "gthr-A-cut-b128", "BatchTopK-b32", 16)["standing"] == "within both margins"


def test_the_comparison_is_on_the_count_matched_scores_and_the_count_as_trained_is_judged_apart():
    reference = cell("BatchTopK-b32", 64, [0.893] * 3, [0.153] * 3)
    ours = cell("gthr-v2-b32", 64, [0.893] * 3, [0.153] * 3, l0s=[64.2, 63.5, 64.9])
    for f in ours:
        f["eval"]["explained_variance"] = 0.5   # as trained; not what is compared
    row = controller.against(reference + ours, "gthr-v2-b32", "BatchTopK-b32", 64)
    assert row["within"] and row["d_ev"] == pytest.approx(0.0)
    assert row["l0_as_trained"] == [64.2, 63.5, 64.9] and not row["on_target"]   # 64.9 is 1.4% over


def passing():
    finals = []
    for contexts in controller.BATCHES:
        for k in controller.KS:
            finals += cell(f"BatchTopK-b{contexts}", k, [0.83, 0.829, 0.831], [0.30, 0.31, 0.32])
            finals += cell(f"gthr-v2-b{contexts}", k, [0.83, 0.829, 0.831], [0.30, 0.31, 0.32])
    return finals


def test_the_stage_passes_when_all_six_cells_are_within_the_margins_and_on_target():
    passed, cells = controller.rule(passing())
    assert passed is True and len(cells) == 6 and controller.failing(cells) == []


def test_one_cell_outside_a_margin_or_off_target_fails_the_stage_and_says_where():
    finals = [f for f in passing() if not f["run"].startswith("c2-gthr-v2-b128-k16")]
    finals += cell("gthr-v2-b128", 16, [0.82, 0.819, 0.821], [0.30, 0.31, 0.32])
    passed, cells = controller.rule(finals)
    assert passed is False and controller.failing(cells) == [(128, 16)]
    finals = [f for f in passing() if not f["run"].startswith("c2-gthr-v2-b8-k64")]
    finals += cell("gthr-v2-b8", 64, [0.83, 0.829, 0.831], [0.30, 0.31, 0.32], l0s=[64.0, 64.0, 65.0])
    assert controller.failing(controller.rule(finals)[1]) == [(8, 64)]


def test_a_stage_with_a_cell_missing_seeds_is_not_judged():
    finals = [f for f in passing() if f["run"] != "c2-gthr-v2-b32-k16-s1"]
    passed, cells = controller.rule(finals)
    assert passed is None and cells[(32, 16)] is None


def test_what_a_failure_means_follows_the_plan():
    assert controller.after_failure([(128, 16), (128, 64)]) == "fails at 128 contexts only: one retry with an adaptive hand-over; if it still fails there, continue and state the limit in steps"
    assert controller.after_failure([(8, 16)]).startswith("fails at 8 or 32 contexts: one retry with an adaptive hand-over; if it still fails there, stop and report")


# ------------------------------------------------------------------- the count's trace after it first arrives


def trace(values, k=16, every=5):
    return [{"step": i * every, "l0": v} for i, v in enumerate(values)]


def test_a_trace_that_stays_inside_the_band_once_it_arrives_is_clean():
    assert controller.label_trace(trace([2000, 400, 60, 16.5] + [16.2, 15.9] * 50), 16) == "clean"


def test_a_trace_that_leaves_on_one_side_early_and_comes_back_is_a_one_sided_early_excursion():
    values = [2000, 300, 16.4] + [18.5] * 10 + [16.1] * 200
    assert controller.label_trace(trace(values), 16) == "one-sided early excursion"


def test_a_trace_that_leaves_on_both_sides_is_ringing():
    values = [2000, 300, 16.4] + [18.5, 18.2, 16.0, 14.1, 13.9, 16.0] * 4 + [16.0] * 100
    assert controller.label_trace(trace(values), 16) == "ringing"


def test_a_trace_that_stays_out_on_one_side_late_is_named_as_neither():
    values = [2000, 300, 16.4] + [16.0] * 100 + [18.5] * 100
    assert controller.label_trace(trace(values), 16) == "one-sided, not early"
    assert controller.label_trace(trace([2000, 900, 500]), 16) == "never arrives"


# ------------------------------------------------------------------------------- stage 3a: a higher budget


def test_stage_3a_is_the_three_arms_at_k_128_at_32_contexts_under_their_own_names():
    high = by_name(controller.high_l0_configs())
    assert sorted(high) == sorted(f"c3-{arm}-b32-k128-s{seed}" for arm in ("BatchTopK", "gthr-v2", "warm-10+bw-0.03") for seed in (42, 0, 1))
    for name, c in high.items():
        RunConfig.model_validate(c)
        twin = ALL[name.replace("c3-", "c2-").replace("k128", "k64")]
        apart = differing(c, twin)
        assert apart <= {"run.name", "run.test", "trainable.activation.k", "trainable.activation.warm_start.k",
                         "trainable.activation.average_from_step", "objective.terms", "eval.matched.target_l0"}, name
        assert c["run"]["test"] == "high-l0" and c["eval"]["matched"]["target_l0"] == 128.0


def test_a_trace_is_read_at_the_resolution_of_one_128_context_batch_whatever_the_batch_size():
    # on target at the first step, then single small batches that scatter by 12% either way
    rows = [{"step": i, "l0": 16.0 + (0.0 if i == 0 else 2.0 if i % 2 else -2.0)} for i in range(64)]
    assert controller.label_trace(rows, 16) == "ringing"
    pooled = controller.pooled(rows, contexts=8)       # 16 steps of 8 contexts hold the tokens of one step of 128
    assert [row["step"] for row in pooled] == [15, 31, 47, 63] and all(abs(row["l0"] - 16.0) < 0.2 for row in pooled)
    assert controller.label_trace(pooled, 16) == "clean"
    assert controller.pooled(rows, contexts=128) == [{"step": row["step"], "l0": row["l0"]} for row in rows]


# ------------------------------------------------------ the rule at the threshold that ships (2026-11-15)


def test_the_128_context_cells_are_run_again_keeping_the_mean_of_the_threshold_over_the_last_5_percent_of_steps():
    again = by_name(controller.averaged_configs())
    assert sorted(again) == sorted(f"c2-gthr-v2a-b128-k{k}-s{seed}" for k in (16, 64) for seed in (42, 0, 1))
    c = again["c2-gthr-v2a-b128-k16-s0"]
    assert differing(c, ALL["c2-gthr-v2-b128-k16-s0"]) == {"run.name", "run.arm", "trainable.activation.average_from_step"}
    assert c["trainable"]["activation"]["average_from_step"] == 2312 - 116 and controller.average_from(37000) == 35150


def shipped_cell(arm, k, l0s, last=None, ev=0.83, loss=0.30, rescored=True):
    out = []
    for seed, l0, final_l0 in zip((42, 0, 1), l0s, last or l0s):
        scored = {"explained_variance": ev, "ce_delta": loss, "l0": l0}
        f = {"run": f"c2-{arm}-k{k}-s{seed}", "arm": arm, "seed": seed, "test": "controller"}
        if arm.startswith("BatchTopK") or not rescored:
            f.update({"eval": scored, "eval_last_value": {"l0": final_l0, "explained_variance": ev}} if not arm.startswith("BatchTopK") else {"eval": scored})
        else:
            f.update({"eval": {**scored, "l0": final_l0}, "eval_averaged": scored})
        f["eval_matched"] = scored
        out.append(f)
    return out


def shipped_finals(b8_l0=(15.9, 15.9, 15.9)):
    finals = []
    for contexts in controller.BATCHES:
        for k in controller.KS:
            finals += shipped_cell(f"BatchTopK-b{contexts}", k, [k * 0.995] * 3)
            if contexts == 128:   # trained again, the run keeps its own average
                finals += shipped_cell(f"gthr-v2a-b{contexts}", k, [k * 0.996] * 3, last=[k * 1.004] * 3, rescored=False)
            else:                 # the first runs, scored again at the averaged threshold
                l0s = list(b8_l0) if (contexts, k) == (8, 16) else [k * 0.995] * 3
                finals += shipped_cell(f"gthr-v2-b{contexts}", k, l0s, last=[k * 1.02, k * 0.98, k * 1.015])
    return finals


def test_the_rule_is_read_at_the_threshold_that_ships_with_the_last_value_reported_beside_it():
    passed, cells = controller.rule_shipped(shipped_finals())
    assert passed is True
    row = cells[32, 64]
    assert row["l0_as_trained"] == pytest.approx([63.68] * 3) and row["l0_last_value"] == pytest.approx([65.28, 62.72, 64.96])
    assert row["on_target"] and row["within"]
    assert cells[128, 16]["l0_last_value"] == pytest.approx([16.064] * 3) and cells[128, 16]["l0_as_trained"] == pytest.approx([15.936] * 3)


def test_a_shipped_count_off_target_in_one_seed_still_fails_the_cell():
    passed, cells = controller.rule_shipped(shipped_finals(b8_l0=(15.9, 15.9, 16.3)))
    assert passed is False and controller.failing(cells) == [(8, 16)]


def test_the_shipped_rule_is_not_judged_until_every_cell_has_a_run_at_its_averaged_threshold():
    finals = [f for f in shipped_finals() if "gthr-v2a" not in f["run"]]
    assert controller.rule_shipped(finals)[0] is None
