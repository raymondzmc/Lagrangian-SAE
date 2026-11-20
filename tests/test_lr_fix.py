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
    later = {"optim.repeat": False, "optim.accumulate": 1, "log.snapshot_at": []}   # added after the run, at their defaults
    assert differing(made, yaml.safe_load(path.read_text())) == set(later)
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
