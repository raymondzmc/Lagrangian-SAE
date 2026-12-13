"""The plan of 2026-11-17 (plans/archive/2026-11-17-icml-neuron-basis.md): settings, budgets and the timing pilot."""
import pytest
from lsae.config import RunConfig
from lsae.experiments import neurons, t3

from test_screen import differing


def test_the_larger_qwen_reads_the_smaller_ones_tokens_and_has_its_own_size():
    q = neurons.QWEN15
    assert (q.test, q.model, q.n_layers, q.n_neurons) == ("nq15", "Qwen/Qwen2.5-1.5B", 28, 8960)
    assert (q.token_file, q.token_sha256, q.train, q.val, q.test_rows) == (
        t3.QWEN.token_file, t3.QWEN.token_sha256, t3.QWEN.train, t3.QWEN.val, t3.QWEN.test_rows)
    assert q.budgets == (12544, 75264) and all(k % 28 == 0 for k in q.budgets)   # 5% and 30% of 250,880


def test_the_timing_pilot_is_a_tenth_of_one_threshold_run_at_eight_contexts_and_again_at_four():
    runs = {c["run"]["name"]: c for c in neurons.timing_configs()}
    assert set(runs) == {"nq15-M-timing-b8-K12544-s42", "nq15-M-timing-b4-K12544-s42"}
    for contexts, c in ((8, runs["nq15-M-timing-b8-K12544-s42"]), (4, runs["nq15-M-timing-b4-K12544-s42"])):
        cfg = RunConfig.model_validate(c)
        assert cfg.n_steps == 500 and c["data"]["batch_contexts"] == contexts and c["eval"]["batch_contexts"] == contexts
        assert c["eval"]["split"] == "val" and c["eval"]["contexts"] == 96
    full = t3.config("M-dual", 12544, 42, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=neurons.QWEN15)
    assert differing(runs["nq15-M-timing-b8-K12544-s42"], full) == {"run.name", "run.arm", "optim.train_contexts", "eval.split", "eval.contexts"}
    # and the full run is T3's Qwen run on the larger model at its own budget
    small = t3.config("M-dual", 5832, 42, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=t3.QWEN)
    assert differing(full, small) == {"run.name", "run.test", "model.name", "trainable.mask.initial_active", "objective.terms",
                                      "eval.contexts",   # scored on all 2,000 test contexts, where T3 used 800
                                      "optim.train_contexts"}   # 5,000 steps of 4 contexts once the pilot had run
    assert full["eval"]["contexts"] == 2000
    assert full["objective"]["terms"][0]["target"] == 12544.0


# ------------------------------------------------------------------------------ gate 1's configs (task 8)


def realloc():
    return {(old, k, seed): [k // s.n_layers] * s.n_layers for old, s in (("t3", neurons.GPT2), ("t3q", neurons.QWEN))
            for k in s.budgets for seed in neurons.SEEDS}


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


def test_budgets_are_the_plans_table():
    assert neurons.budgets(neurons.GPT2) == [732, 1848, 3684, 11064, 18432]
    assert neurons.budgets(neurons.QWEN) == [2328, 5832, 11664, 35016, 58368]
    assert neurons.budgets(neurons.QWEN15) == [12544, 75264]


def test_every_static_gate_1_config_validates_and_is_named_by_test_arm_budget_and_seed():
    runs = by_name(neurons.gate1_static_configs(realloc()))
    for name, c in runs.items():
        RunConfig.model_validate(c)
        assert neurons.key({"run": name})[1] == c["run"]["arm"]
    assert len(runs) == 2 * 5 * 3 * (6 + 3 + 1) + 2 * 3 * 3 + 2 * 5 * 2 + 2 + 2 * 2 * 2 * 2
    assert "ng-M-dual-K11064-s0" in runs and "nq-attribution-K58368-s1" in runs and "ng-topk-realloc-K732-s42" in runs


def test_the_learned_arm_at_a_new_budget_is_t3s_run_with_per_step_logs_two_validation_points_and_an_average():
    ours = by_name(neurons.gate1_static_configs(realloc()))["ng-M-dual-K11064-s42"]
    theirs = t3.config("M-dual", 11064, 42, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=t3.GPT2)
    assert differing(ours, theirs) == {"run.name", "run.test", "log.every_steps", "log.validate_at", "eval.contexts",
                                       "eval.matched", "trainable.mask.average_from_step"}
    assert ours["trainable"]["mask"]["average_from_step"] == 2500 - 125 and ours["log"]["validate_at"] == [0.9, 1.0]
    assert ours["eval"]["matched"] == {"target_l0": 11064.0, "split": "val", "contexts": 100, "tolerance": 0.001}


def test_t3s_learned_runs_are_scored_again_from_their_checkpoints_by_runs_of_no_steps():
    c = by_name(neurons.gate1_static_configs(realloc()))["nq-M-dual-K5832-s0"]
    cfg = RunConfig.model_validate(c)
    assert c["run"]["init_from"] == "starts/t3q-M-dual-K5832-s0" and cfg.n_steps == 0
    t3_mask = t3.config("M-dual", 5832, 0, step_size=0.1, proportional_gain=1.0, lr=0.1, setting=t3.QWEN)["trainable"]
    assert c["trainable"] == t3_mask                                     # the same mask, so its checkpoint loads
    assert c["eval"]["contexts"] == 2000 and c["eval"]["matched"]["contexts"] == 400


def test_the_references_and_baselines_are_the_masks_the_plan_defines():
    runs = by_name(neurons.gate1_static_configs(realloc()))
    assert runs["ng-L-pct-K1848-s0"]["trainable"]["mask"] == {"kind": "threshold", "bandwidth": 0.2, "initial_active": 1848.0, "per": "layer"}
    assert runs["ng-topk-random-K1848-s1"]["trainable"]["mask"] == {"kind": "topk_layer", "k": [154] * 12, "score": "random", "seed": 1}
    assert runs["ng-topk-inverse-K1848-s1"]["trainable"]["mask"]["score"] == "inverse"
    assert runs["ng-attribution-K1848-s1"]["trainable"]["mask"] == {"kind": "topk_pooled", "k": 1848, "score": "attribution"}
    greedy = runs["nq-topk-greedy-m10-K5832-s42"]
    assert greedy["trainable"]["mask"] == {"kind": "topk_greedy", "k": 5832, "move_share": 0.1, "greedy_batches": 72}
    assert greedy["eval"]["split"] == "val" and greedy["eval"]["contexts"] == 1000
    corr = runs["ng-topk-uniform+rcorr-lr0.001-K11064-s42"]
    assert corr["trainable"]["correction"] == "recon_skip" and corr["trainable"]["train"] == "correction"
    assert runs["ng-topk-uniform+corr-lr0.001-K11064-s42"]["trainable"]["correction"] == "linear"   # the ablation
    assert corr["objective"]["terms"] == [] and RunConfig.model_validate(corr).n_steps == 2500


def test_the_larger_model_takes_four_contexts_a_step_for_t3s_steps_and_calibrates_on_as_many_tokens():
    c = neurons.config("M-dual", neurons.QWEN15, 12544, 0)
    cfg = RunConfig.model_validate(c)
    assert cfg.n_steps == 5000 and c["data"]["batch_contexts"] == 4 and c["trainable"]["calibration_batches"] == 32


# ------------------------------------------------------------------------------ the rules (task 8)


def scored(test, arm, k, seed, kl, active=None):
    e = {"kl": kl, "active": float(k if active is None else active)}
    return {"run": f"{test}-{arm}-K{k}-s{seed}", "seed": seed, "steps": 0, "eval_matched": e}


def cell(test, k, learned, others):
    out = [scored(test, "M-dual", k, s, kl) for s, kl in zip(neurons.SEEDS, learned)]
    for arm in neurons.UNTRAINED:
        out += [scored(test, arm, k, s, others.get(arm, 2.0)) for s in neurons.SEEDS]
    return out


def test_a_lead_needs_thirty_percent_in_every_seed_and_a_fail_is_a_mean_under_fifteen():
    finals = cell("ng", 1848, [0.69, 0.69, 0.69], {"topk-uniform": 1.0})
    assert neurons.lead(finals, "M-dual", "topk-uniform", neurons.GPT2, 1848)["standing"] == "lead"   # 31%
    finals = cell("ng", 1848, [0.65, 0.65, 0.72], {"topk-uniform": 1.0})
    assert neurons.lead(finals, "M-dual", "topk-uniform", neurons.GPT2, 1848)["standing"] == "unresolved"
    finals = cell("ng", 1848, [0.86, 0.86, 0.86], {"topk-uniform": 1.0})
    assert neurons.lead(finals, "M-dual", "topk-uniform", neurons.GPT2, 1848)["standing"] == "fail"
    off = cell("ng", 1848, [0.5, 0.5, 0.5], {"topk-uniform": 1.0})
    off[0]["eval_matched"]["active"] = 1848 * 1.02
    assert neurons.lead(off, "M-dual", "topk-uniform", neurons.GPT2, 1848)["standing"] == "off target"
    missing = [f for f in finals if f["run"] != "ng-topk-uniform-K1848-s1"]
    assert neurons.lead(missing, "M-dual", "topk-uniform", neurons.GPT2, 1848) is None


def test_the_best_competitor_is_the_untrained_arm_with_the_lowest_kl_and_never_a_reference():
    finals = cell("ng", 1848, [0.5] * 3, {"topk-greedy": 0.9})
    finals += [scored("ng", "attribution", 1848, s, 0.1) for s in neurons.SEEDS]
    assert neurons.best_untrained(finals, neurons.GPT2, 1848) == "topk-greedy"
    assert neurons.best_untrained(finals[3:], neurons.GPT2, 1848) == "topk-greedy"
    assert neurons.best_untrained([f for f in finals if "L-pct" not in f["run"]], neurons.GPT2, 1848) is None


def all_cells(gpt2_learned, qwen_learned):
    out = []
    for setting, learned in ((neurons.GPT2, gpt2_learned), (neurons.QWEN, qwen_learned)):
        for k, kl in zip(neurons.budgets(setting), learned):
            out += cell(setting.test, k, [kl] * 3, {"topk-uniform": 1.0})
    return out


def test_gate_1_passes_with_three_leads_on_both_models_and_fails_with_three_fails_on_either():
    assert neurons.gate1(all_cells([0.5] * 3 + [0.9] * 2, [0.5] * 3 + [0.95] * 2))["outcome"] == "pass"
    assert neurons.gate1(all_cells([0.5] * 5, [0.9] * 3 + [0.5] * 2))["outcome"] == "fail"
    assert neurons.gate1(all_cells([0.5] * 5, [0.5] * 2 + [0.8] * 3))["outcome"] == "unresolved"
    assert neurons.gate1(all_cells([0.5] * 5, [0.5] * 5)[:-1])["outcome"] is None


def test_gate_3_passes_with_a_lead_at_both_budgets():
    finals = []
    for k in neurons.QWEN15.budgets:
        finals += [scored("nq15", "M-dual", k, s, 0.5) for s in neurons.SEEDS]
        finals += [scored("nq15", "topk-uniform", k, s, 1.0) for s in neurons.SEEDS]
    assert neurons.gate3(finals, ["topk-uniform"])["outcome"] == "pass"
    assert neurons.gate3(finals[:-1], ["topk-uniform"])["outcome"] is None


def test_the_share_at_which_kl_falls_under_a_tenth_of_a_nat_is_interpolated_in_log_share():
    finals = []
    for k, kl in zip(neurons.budgets(neurons.GPT2), [0.6, 0.3, 0.2, 0.05, 0.02]):
        finals += [scored("ng", "M-dual", k, s, kl) for s in neurons.SEEDS]
    crossing = neurons.kl_crossing(finals, neurons.GPT2, "M-dual")
    assert 0.10 < crossing < 0.30
    assert neurons.kl_crossing(finals, neurons.GPT2, "M-dual", level=0.01) is None


# ------------------------------------------------------------------------------ the convergence rule


def validated(test, arm, k, seed, kl90, kl100):
    return {"run": f"{test}-{arm}-K{k}-s{seed}", "validation": [{"step": 1, "kl": kl90}, {"step": 2, "kl": kl100}]}


def test_a_cell_doubles_its_steps_when_its_validation_kl_moves_more_than_one_percent_over_the_last_tenth():
    finals = [validated("ng", "M-dual", 11064, s, 0.0577, 0.0575) for s in neurons.SEEDS]
    finals += [validated("ng", "M-dual", 18432, s, 0.0212, 0.0208) for s in neurons.SEEDS]
    finals += [validated("ng", "M-dual-check", 1848, 42, 0.356, 0.352)]
    assert neurons.doubled_cells(finals) == {("ng", 18432), ("ng", 1848)}


def test_a_doubled_cell_trains_every_arm_for_twice_the_steps_and_the_learned_arm_afresh():
    c = neurons.config("M-dual", neurons.GPT2, 1848, 0, long=True)
    cfg = RunConfig.model_validate(c)
    assert cfg.n_steps == 5000 and "init_from" not in c["run"] or c["run"].get("init_from") is None
    assert c["trainable"]["mask"]["average_from_step"] == 5000 - 250
    hc = neurons.config("HC-static", neurons.GPT2, 1848, 0, lr=0.1, long=True)
    assert RunConfig.model_validate(hc).n_steps == 5000 and hc["objective"]["terms"][0]["target_warmup"]["steps"] == 4000
    corr = neurons.config("topk-uniform+rcorr", neurons.QWEN, 35016, 0, lr=1e-4, long=True)
    assert RunConfig.model_validate(corr).n_steps == 10000


def test_doubled_runs_have_their_own_names_and_the_rule_reads_them_in_place_of_the_short_ones():
    c = neurons.config("M-dual", neurons.GPT2, 1848, 0, long=True)
    assert c["run"]["name"] == "ngl-M-dual-K1848-s0" and c["run"]["test"] == "ngl"
    short = [scored("ng", "M-dual", 1848, s, 0.5) for s in neurons.SEEDS]
    long = [scored("ngl", "M-dual", 1848, s, 0.4) for s in neurons.SEEDS]
    base = [scored("ng", "topk-uniform", 1848, s, 1.0) for s in neurons.SEEDS]
    assert neurons.lead(short + base, "M-dual", "topk-uniform", neurons.GPT2, 1848)["mean"] == pytest.approx(0.5)
    assert neurons.lead(short + long + base, "M-dual", "topk-uniform", neurons.GPT2, 1848)["mean"] == pytest.approx(0.6)
    pilots = [validated("nq", f"topk-uniform+rcorr-lr{lr:g}", 35016, 42, kl, kl) for lr, kl in ((1e-4, 0.2), (1e-3, 0.6))]
    corr = neurons.doubled_configs(pilots, {("nq", 35016)})
    assert {c["optim"]["lr"] for c in corr if "rcorr" in c["run"]["arm"]} == {1e-4}
    starts = {c["run"].get("init_from") for c in corr if c["run"]["arm"] == "M-dual+rcorr"}
    assert starts == {f"starts/nql-M-dual-K35016-s{s}" for s in neurons.SEEDS}


def test_gate_3s_doubled_cells_run_the_learned_mask_on_three_seeds_and_the_correction_on_one_at_twice_the_steps():
    pilots = [validated("nq", f"topk-uniform+rcorr-lr{lr:g}", k, 42, kl, kl) for k in (5832, 35016) for lr, kl in ((1e-4, 0.2), (1e-3, 0.6))]
    configs = {c["run"]["name"]: c for c in neurons.doubled_gate3_configs(pilots, {("nq15", 12544), ("nq15", 75264)})}
    assert set(configs) == {f"nq15l-M-dual-K{k}-s{s}" for k in (12544, 75264) for s in neurons.SEEDS} | {
        f"nq15l-topk-uniform+rcorr-K{k}-s42" for k in (12544, 75264)}
    c = RunConfig.model_validate(configs["nq15l-M-dual-K75264-s0"])
    assert c.n_steps == 10000 and not c.optim.repeat and c.data.batch_contexts == 4
    short = [scored("nq15", "M-dual", 12544, s, 0.7) for s in neurons.SEEDS]
    long = [scored("nq15l", "M-dual", 12544, s, 0.6) for s in neurons.SEEDS]
    assert neurons.mean_kl(short + long, neurons.QWEN15, "M-dual", 12544) == pytest.approx(0.6)


# ----------------------------------------------------------------------------------- the joint correction test (19 Nov)


def test_the_joint_arm_is_the_learned_mask_with_the_published_correction_trained_beside_it_at_its_own_rate():
    joint = neurons.config("M-dual+rcorr-joint", neurons.GPT2, 1848, 0, lr=1e-3, long=True)
    learned = neurons.config("M-dual", neurons.GPT2, 1848, 0, long=True)
    assert joint["run"]["name"] == "ngl-M-dual+rcorr-joint-K1848-s0"
    assert differing(joint, learned) == {"run.name", "run.arm", "trainable.correction", "trainable.train", "trainable.correction_lr"}
    cfg = RunConfig.model_validate(joint)
    assert (cfg.trainable.correction, cfg.trainable.train, cfg.trainable.correction_lr) == ("recon_skip", "both", 1e-3)
    assert cfg.optim.lr == 0.1 and cfg.n_steps == 5000
    with pytest.raises(ValueError):
        neurons.config("M-dual+rcorr-joint", neurons.GPT2, 1848, 0)


def test_the_joint_runs_take_each_cells_correction_rate_and_steps_from_top_k_with_the_correction():
    rates = {("ng", 1848): (1e-3, 1e-4), ("ng", 11064): (1e-4, 1e-3), ("nq", 5832): (1e-4, 1e-3), ("nq", 35016): (1e-4, 1e-3)}
    finals = [validated(test, f"topk-uniform+rcorr-lr{lr:g}", k, 42, kl, kl)
              for (test, k), (best, other) in rates.items() for lr, kl in ((best, 0.1), (other, 0.5))]
    runs = {c["run"]["name"]: c for c in neurons.joint_configs(finals)}
    assert len(runs) == 12
    expected = {"ngl": (1848, 1e-3, 5000), "ng": (11064, 1e-4, 2500), "nq": (5832, 1e-4, 5000), "nql": (35016, 1e-4, 10000)}
    for test, (k, lr, n) in expected.items():
        for seed in neurons.SEEDS:
            cfg = RunConfig.model_validate(runs[f"{test}-M-dual+rcorr-joint-K{k}-s{seed}"])
            assert cfg.trainable.correction_lr == lr and cfg.n_steps == n
    assert neurons.joint_configs(finals[:-1]) == []   # a pilot missing: nothing until every rate is known


def scored(test, arm, k, seed, kl):
    return {"run": f"{test}-{arm}-K{k}-s{seed}", "eval_matched": {"kl": kl, "active": float(k)}}


def test_the_joint_rule_beats_by_fifteen_percent_on_average_with_every_seed_lower_and_becomes_the_method_at_five_percent_on_both():
    def cell(test, k, joint, topk):
        return [scored(test, "M-dual+rcorr-joint", k, s, j) for s, j in zip(neurons.SEEDS, joint)] + \
               [scored(test, "topk-uniform+rcorr", k, s, t) for s, t in zip(neurons.SEEDS, topk)]
    finals = (cell("ngl", 1848, (0.10, 0.10, 0.10), (0.166, 0.166, 0.166))       # 40% lower in every seed: leads
              + cell("ng", 11064, (0.040, 0.040, 0.040), (0.036, 0.036, 0.036))  # higher: neither
              + cell("nq", 5832, (0.36, 0.36, 0.44), (0.43, 0.43, 0.43))         # one seed higher: does not beat
              + cell("nql", 35016, (0.15, 0.16, 0.15), (0.19, 0.19, 0.19)))      # 20% lower on average: beats
    r = neurons.joint_reading(finals)
    assert r["cells"][("gpt2", 1848)]["standing"] == "leads"
    assert r["cells"][("gpt2", 11064)]["standing"] == "neither"
    assert r["cells"][("qwen", 5832)]["standing"] == "neither"
    assert r["cells"][("qwen", 35016)]["standing"] == "beats"
    assert r["method"] is False
    better = [f if not (f["run"].startswith("nq-M-dual+rcorr-joint") and f["run"].endswith("s1")) else
              scored("nq", "M-dual+rcorr-joint", 5832, 1, 0.36) for f in finals]
    assert neurons.joint_reading(better)["method"] is True
    assert neurons.joint_reading(finals[:-1])["method"] is None   # a run missing: no verdict
