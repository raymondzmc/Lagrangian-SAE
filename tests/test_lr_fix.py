"""The drift check of 19 Nov (plan addendum): the learned mask on Qwen2.5-0.5B at 30%, seed 42, with a lower rate,
a narrower kernel or a short schedule; every other setting is the gate 1 run's."""
import pytest

from lsae.config import RunConfig
from lsae.experiments import neurons

from test_screen import differing


def test_each_variant_changes_only_its_setting_and_its_name():
    base = neurons.config("M-dual", neurons.QWEN, 35016, 42)
    runs = {c["run"]["name"]: c for c in neurons.drift_configs()}
    assert set(runs) == {"nq-M-dual-lr0.01-K35016-s42", "nq-M-dual-lr0.03-K35016-s42",
                         "nq-M-dual-bw0.05-K35016-s42", "nq-M-dual-short-K35016-s42"}
    names = {"run.name", "run.arm"}
    assert differing(runs["nq-M-dual-lr0.01-K35016-s42"], base) == names | {"optim.lr"}
    assert runs["nq-M-dual-lr0.01-K35016-s42"]["optim"]["lr"] == 0.01
    assert runs["nq-M-dual-lr0.03-K35016-s42"]["optim"]["lr"] == 0.03
    assert differing(runs["nq-M-dual-bw0.05-K35016-s42"], base) == names | {"trainable.mask.bandwidth"}
    assert runs["nq-M-dual-bw0.05-K35016-s42"]["trainable"]["mask"]["bandwidth"] == 0.05
    short = runs["nq-M-dual-short-K35016-s42"]
    assert differing(short, base) == names | {"optim.train_contexts", "trainable.mask.average_from_step"}
    cfg = RunConfig.model_validate(short)
    assert cfg.n_steps == 500 and cfg.trainable.mask.average_from_step == 475
    assert all(RunConfig.model_validate(c).n_steps == 5000 for n, c in runs.items() if "short" not in n)


def test_the_base_is_the_gate_1_run_that_drifted():
    import yaml
    from pathlib import Path
    path = Path(__file__).parents[1] / "runs" / "nq-M-dual-K35016-s42" / "config.yaml"
    if not path.exists():
        import pytest
        pytest.skip("the gate 1 run is not on this machine")
    made = RunConfig.model_validate(neurons.config("M-dual", neurons.QWEN, 35016, 42)).to_dict()
    # defaults filled in, as the run recorded them; optim.repeat came later and its default is what the run did
    later = {"optim.repeat": False, "optim.accumulate": 1, "log.snapshot_at": [], "trainable.instrument": False,
             "optim.consistency_scaled": False, "trainable.init_correction": False,
             "trainable.loss": "kl", "optim.matrix_optimizer": "adam", "optim.fused": False, "trainable.slice_gradients": False,
             "trainable.student_devices": 1, "optim.clip": "torch"}   # settings whose default is None do not count as a difference   # added after the run, at their defaults
    assert differing(made, yaml.safe_load(path.read_text())) == set(later) | {"trainable.mask.units"}
    assert made["trainable"]["mask"]["units"] == "neuron"   # added 27 Nov; its default is what the run did
    assert all(made[k.split(".")[0]][k.split(".")[1]] == v for k, v in later.items())


# ----------------------------------------------------------------------------------- the diagnosis (plan of 2026-11-20)

SNAPS_0 = [i / 20 for i in range(21)]
SNAPS_2 = [i / 10 for i in range(11)]


def test_step_0_reruns_the_drifting_cell_and_two_healthy_ones_with_snapshots_and_nothing_else_changed():
    runs = {c["run"]["name"]: c for c in neurons.diagnosis_configs(0)}
    cells = {"nq-M-dual-snap-K35016-s42": (neurons.QWEN, 35016), "ng-M-dual-snap-K11064-s42": (neurons.GPT2, 11064),
             "nq-M-dual-snap-K5832-s42": (neurons.QWEN, 5832)}
    assert set(runs) == set(cells)
    for name, (setting, k) in cells.items():
        base = neurons.config("M-dual", setting, k, 42)
        assert differing(runs[name], base) == {"run.name", "run.arm", "log.snapshot_at"}
        assert runs[name]["log"]["snapshot_at"] == pytest.approx(SNAPS_0)


def test_step_2_removes_one_suspect_per_run_at_the_drifting_cell():
    runs = {c["run"]["name"]: c for c in neurons.diagnosis_configs(2, final_multiplier=0.2086)}
    base = neurons.config("M-dual", neurons.QWEN, 35016, 42)
    snap = {"run.name", "run.arm", "log.snapshot_at"}
    acc = runs["nq-M-dual-acc4-K35016-s42"]
    assert differing(acc, base) == snap | {"optim.accumulate", "optim.train_contexts", "optim.repeat"}
    cfg = RunConfig.model_validate(acc)
    assert cfg.optim.accumulate == 4 and cfg.n_steps == 5000 and cfg.optim.repeat
    frozen = runs["nq-M-dual-frozen-K35016-s42"]
    assert differing(frozen, base) == snap | {"objective.terms"}
    term = RunConfig.model_validate(frozen).objective.terms[0]
    assert (term.controller.kind, term.controller.value, term.penalty.kind) == ("fixed", 0.2086, "hinge")
    assert differing(runs["nq-M-dual-bw0.4-K35016-s42"], base) == snap | {"trainable.mask.bandwidth"}
    perlayer = runs["nq-M-dual-perlayer-snap-K35016-s42"]
    assert differing(perlayer, neurons.config("M-dual-perlayer", neurons.QWEN, 35016, 42)) == snap
    corr = runs["nq-topk-uniform+rcorr-curve-K35016-s42"]
    assert differing(corr, neurons.config("topk-uniform+rcorr", neurons.QWEN, 35016, 42, lr=1e-4)) == {"run.name", "run.arm", "log.validate_at"}
    assert corr["log"]["validate_at"] == pytest.approx([i / 20 for i in range(1, 21)])
    long = RunConfig.model_validate(runs["nq-M-dual-lr0.01-long-K35016-s42"])
    assert long.optim.lr == 0.01 and long.n_steps == 20000 and long.optim.repeat
    assert long.trainable.mask.average_from_step == 19000
    assert all(runs[n]["log"]["snapshot_at"] == pytest.approx(SNAPS_2) for n in runs if "rcorr" not in n)
    assert len(runs) == 6


def test_an_accumulated_run_is_priced_at_every_batch_it_reads():
    runs = {c["run"]["name"]: RunConfig.model_validate(c) for c in neurons.diagnosis_configs(2, final_multiplier=0.2)}
    plain = RunConfig.model_validate(neurons.config("M-dual", neurons.QWEN, 35016, 42))
    extra = 3 * plain.n_steps * neurons.SECONDS_A_STEP[plain.model.name] / 3600   # three more batches a step
    assert neurons.run_hours(runs["nq-M-dual-acc4-K35016-s42"]) - neurons.run_hours(plain) == pytest.approx(extra)


def test_the_full_size_check_is_the_drifting_cell_for_forty_steps_with_three_snapshots():
    (c,) = neurons.diagnosis_configs("check")
    cfg = RunConfig.model_validate(c)
    assert c["run"]["name"] == "nq-M-dual-snapcheck-K35016-s42" and cfg.n_steps == 40
    assert cfg.log.snapshot_at == [0.0, 0.5, 1.0] and cfg.optim.warmup_steps == 10
    assert cfg.trainable.mask.average_from_step == 38


# ----------------------------------------------------------------------------------- the rate follow-up (21 Nov)


def test_the_rate_runs_are_the_learned_mask_at_rate_0_01_in_five_cells_and_three_seeds_less_the_one_done():
    runs = {c["run"]["name"]: c for c in neurons.rate_configs()}
    cells = [(neurons.QWEN, 5832), (neurons.QWEN, 35016), (neurons.QWEN, 58368), (neurons.QWEN15, 12544), (neurons.QWEN15, 75264)]
    expected = {f"{s.test}-M-dual-lr0.01-K{k}-s{seed}" for s, k in cells for seed in neurons.SEEDS} - {"nq-M-dual-lr0.01-K35016-s42"}
    assert set(runs) - {"nq-M-dual-b0.99-K35016-s42"} == expected and len(expected) == 14
    for s, k in cells:
        for seed in neurons.SEEDS:
            name = f"{s.test}-M-dual-lr0.01-K{k}-s{seed}"
            if name in runs:
                assert differing(runs[name], neurons.config("M-dual", s, k, seed)) == {"run.name", "run.arm", "optim.lr"}
                assert runs[name]["optim"]["lr"] == 0.01
    momentum = runs["nq-M-dual-b0.99-K35016-s42"]
    assert differing(momentum, neurons.config("M-dual", neurons.QWEN, 35016, 42)) == {"run.name", "run.arm", "optim.betas", "log.snapshot_at"}
    assert momentum["optim"]["betas"] == [0.99, 0.999]


def scored_run(test, arm, k, seed, kl, val=None):
    f = {"run": f"{test}-{arm}-K{k}-s{seed}", "eval_matched": {"kl": kl, "active": float(k)}}
    if val is not None:
        f["validation_matched"] = {"kl": val, "active": float(k)}
    return f


def test_the_rate_rule_takes_the_rate_with_the_lower_validation_kl_and_reads_it_against_the_best_untrained_arm():
    k = 35016
    finals = []
    for seed in neurons.SEEDS:
        finals += [scored_run("nql", "M-dual", k, seed, 0.196, val=0.192),          # rate 0.1: the doubled runs, as read
                   scored_run("nq", "M-dual", k, seed, 0.195, val=0.193),           # short runs: not read where doubled
                   scored_run("nq", "M-dual-lr0.01", k, seed, 0.100, val=0.11),
                   scored_run("nq", "L-pct", k, seed, 0.151), scored_run("nq", "topk-uniform", k, seed, 0.167)]
        finals += [scored_run("nq", arm, k, seed, 1.0) for arm in neurons.UNTRAINED if arm not in ("L-pct", "topk-uniform")]
    r = neurons.rate_reading(finals)
    cell = r["cells"][("nq", k)]
    assert cell["rate"] == 0.01 and cell["best_untrained"] == "L-pct"
    assert cell["standing"] == "lead" and cell["lead"]["by_seed"] == pytest.approx([1 - 0.100 / 0.151] * 3)
    assert cell["validation"] == pytest.approx({0.1: 0.192, 0.01: 0.11})
    assert r["high_shares"] is None   # the other cells are not in


def test_where_rate_0_1_validates_better_it_is_kept():
    k = 5832
    finals = []
    for seed in neurons.SEEDS:
        finals += [scored_run("nq", "M-dual", k, seed, 0.88, val=0.87), scored_run("nq", "M-dual-lr0.01", k, seed, 0.95, val=0.94)]
        finals += [scored_run("nq", arm, k, seed, 1.9) for arm in neurons.UNTRAINED]
    cell = neurons.rate_reading(finals)["cells"][("nq", k)]
    assert cell["rate"] == 0.1 and cell["standing"] == "lead"
    assert cell["cost_at_rate_0_01"] == pytest.approx(0.95 / 0.88 - 1)


# ----------------------------------------------------------------------------------- 23 Nov: the fair test, the remaining cells

FAIR_K = 35016
JOINT01 = "M-dual+rcorr-joint-t0.01"


def test_the_fair_tests_pilots_give_both_arms_the_same_correction_grid():
    runs = {c["run"]["name"]: c for c in neurons.fair_pilot_configs()}
    assert set(runs) == {"nq-topk-uniform+rcorr-lr1e-05-K35016-s42"} | {f"nq-{JOINT01}-lr{r:g}-K35016-s42" for r in (1e-5, 1e-4, 1e-3)}
    for rate in (1e-5, 1e-4, 1e-3):
        c = runs[f"nq-{JOINT01}-lr{rate:g}-K35016-s42"]
        base = neurons.config(neurons.JOINT, neurons.QWEN, FAIR_K, 42, lr=rate)
        assert differing(c, base) == {"run.name", "run.arm", "optim.lr"} and c["optim"]["lr"] == 0.01
        assert c["trainable"]["correction_lr"] == rate and RunConfig.model_validate(c).n_steps == 5000
    old = neurons.config("topk-uniform+rcorr-lr0.0001", neurons.QWEN, FAIR_K, 42, lr=1e-4)
    assert differing(runs["nq-topk-uniform+rcorr-lr1e-05-K35016-s42"], old) == {"run.name", "run.arm", "optim.lr"}


def pilot(arm, rate, kl):
    return {"run": f"nq-{arm}-lr{rate:g}-K{FAIR_K}-s42", "validation": [{"step": 1, "kl": kl}, {"step": 2, "kl": kl}]}


def test_the_fair_tests_runs_take_each_arms_chosen_rate_and_rerun_top_k_only_if_its_rate_changed():
    pilots = [pilot(JOINT01, 1e-5, 0.2), pilot(JOINT01, 1e-4, 0.1), pilot(JOINT01, 1e-3, 0.3),
              pilot("topk-uniform+rcorr", 1e-5, 0.3), pilot("topk-uniform+rcorr", 1e-4, 0.19), pilot("topk-uniform+rcorr", 1e-3, 0.66)]
    runs = {c["run"]["name"]: RunConfig.model_validate(c) for c in neurons.fair_configs(pilots)}
    assert set(runs) == {f"nql-{JOINT01}-K{FAIR_K}-s{s}" for s in neurons.SEEDS}
    assert all(c.n_steps == 10000 and c.optim.lr == 0.01 and c.trainable.correction_lr == 1e-4 for c in runs.values())
    pilots[3] = pilot("topk-uniform+rcorr", 1e-5, 0.15)
    runs = {c["run"]["name"]: RunConfig.model_validate(c) for c in neurons.fair_configs(pilots)}
    tuned = {f"nql-topk-uniform+rcorr-tuned-K{FAIR_K}-s{s}" for s in neurons.SEEDS}
    assert tuned <= set(runs) and len(runs) == 6 and all(runs[n].optim.lr == 1e-5 and runs[n].n_steps == 10000 for n in tuned)
    assert neurons.fair_configs(pilots[:-1]) == []


def test_the_fair_rule_reads_the_joint_arm_and_the_mask_alone_against_tuned_top_k_with_the_correction():
    pilots = [pilot(JOINT01, r, kl) for r, kl in ((1e-5, 0.2), (1e-4, 0.1), (1e-3, 0.3))] + \
             [pilot("topk-uniform+rcorr", r, kl) for r, kl in ((1e-5, 0.3), (1e-4, 0.19), (1e-3, 0.66))]
    finals = list(pilots)
    for s in neurons.SEEDS:
        finals += [scored_run("nql", JOINT01, FAIR_K, s, 0.10), scored_run("nql", "topk-uniform+rcorr", FAIR_K, s, 0.174),
                   scored_run("nql", "topk-uniform+rcorr-tuned", FAIR_K, s, 0.01),     # not read: its rate was not chosen
                   scored_run("nq", "M-dual-lr0.01", FAIR_K, s, 0.114)]
    r = neurons.fair_reading(finals)
    assert r["competitor"] == "topk-uniform+rcorr" and r["rates"] == {"joint": 1e-4, "topk": 1e-4}
    assert r["joint"]["standing"] == "leads" and r["joint"]["mean"] == pytest.approx(1 - 0.10 / 0.174)
    assert r["mask_alone"]["standing"] == "leads" and r["mask_alone"]["mean"] == pytest.approx(1 - 0.114 / 0.174)
    weaker = [f if not f["run"].startswith(f"nql-{JOINT01}") else scored_run("nql", JOINT01, FAIR_K, int(f["run"].split("-s")[-1]), 0.14) for f in finals]
    assert neurons.fair_reading(weaker)["joint"]["standing"] == "beats"


def test_the_remaining_cells_run_rate_0_01_on_gpt2_at_every_budget_and_qwen_at_two_and_ten_percent():
    runs = {c["run"]["name"]: c for c in neurons.rate_configs(neurons.REMAINING_CELLS, momentum=False)}
    assert len(runs) == 21 and set(neurons.REMAINING_CELLS) == {("ng", k) for k in (732, 1848, 3684, 11064, 18432)} | {("nq", 2328), ("nq", 11664)}
    c = runs["ng-M-dual-lr0.01-K1848-s0"]
    assert differing(c, neurons.config("M-dual", neurons.GPT2, 1848, 0)) == {"run.name", "run.arm", "optim.lr"}
    assert RunConfig.model_validate(c).n_steps == 2500
    assert len(neurons.rate_configs()) == 15   # the five Qwen cells of 21 Nov, as before
