"""What must be on the laptop before a rented machine is destroyed."""

from lsae.ops import collect


def finish(tmp_path, name, checkpoint=True, read=None):
    run = tmp_path / name
    run.mkdir()
    (run / "final.json").write_text("{}")
    if checkpoint:
        (run / "checkpoint.pt").write_bytes(b"x")
    if read:
        (run / read).write_text("{}")


def test_a_machine_is_complete_when_every_run_has_its_result_and_its_checkpoint_here(tmp_path):
    finish(tmp_path, "a")
    finish(tmp_path, "b")
    assert collect.missing(tmp_path, ["a", "b"]) == []


def test_a_run_without_its_checkpoint_or_its_result_is_named(tmp_path):
    finish(tmp_path, "a", checkpoint=False)
    assert collect.missing(tmp_path, ["a", "b"]) == ["a: no checkpoint.pt", "b: no final.json"]


def test_a_reads_output_is_required_when_a_read_was_asked_for(tmp_path):
    finish(tmp_path, "a", read="read-dead.json")
    finish(tmp_path, "b")
    assert collect.missing(tmp_path, ["a", "b"], read_output="read-dead.json") == ["b: no read-dead.json"]


def test_a_failed_run_blocks_unless_failures_are_allowed_and_then_asks_nothing_of_it(tmp_path):
    finish(tmp_path, "a")
    assert collect.missing(tmp_path, ["a", "b"], failed=["b"]) == ["b: failed on the machine"]
    assert collect.missing(tmp_path, ["a", "b"], failed=["b"], allow_failed=True) == []


def test_commands_are_only_printed_on_a_dry_run(capsys):
    assert collect.act(["false"], dry=True) == 0
    assert "false" in capsys.readouterr().out
    assert collect.act(["false"], dry=False) != 0


def test_a_machine_whose_set_up_failed_is_destroyed_without_waiting_for_runs_that_never_started():
    assert collect.decide(finished=False, failed=["bootstrap"], stage="bootstrap", lacking=["a: no final.json"]) == "destroy"
    assert collect.decide(finished=True, failed=[], stage="runs", lacking=[]) == "destroy"
    assert collect.decide(finished=True, failed=[], stage="runs", lacking=["a: no checkpoint.pt"]) == "keep"
    assert collect.decide(finished=False, failed=[], stage="runs", lacking=[]) == "wait"
    assert collect.decide(finished=False, failed=["a"], stage="runs", lacking=[]) == "wait"   # a run failed, the queue goes on


def test_a_machine_that_ran_one_command_is_held_until_every_expected_file_is_here(tmp_path):
    (tmp_path / "out.json").write_text("{}")
    assert collect.missing(tmp_path / "runs", [], expect=["out.json"], root=tmp_path) == []
    assert collect.missing(tmp_path / "runs", [], expect=["out.json", "other.json"], root=tmp_path) == ["other.json: not here"]
    assert collect.missing(tmp_path / "runs", [], failed=["script"], expect=["out.json"], root=tmp_path) == ["script: failed on the machine"]


# ------------------------------------------------------------------ found by the final review of 18 Nov


def test_a_failed_step_that_set_up_survives_does_not_count_as_a_failed_set_up():
    assert collect.decide(finished=False, failed=["smoke-tokens"], stage="runs", lacking=[]) == "wait"


def test_a_machine_whose_fetch_failed_is_kept_even_when_its_files_are_here():
    assert collect.decide(finished=True, failed=[], stage="runs", lacking=[], fetched=False) == "keep"


def test_a_command_that_runs_past_its_time_is_reported_and_does_not_raise():
    assert collect.act(["sleep", "5"], dry=False, timeout=0.3) != 0


def test_two_ledgers_updating_different_machines_keep_both_writes(tmp_path):
    from lsae.ops.fleet import Ledger

    path = tmp_path / "ledger.json"
    first = Ledger(path)
    first.add({"id": 1, "state": "ready"})
    first.add({"id": 2, "state": "ready"})
    a, b = Ledger(path), Ledger(path)                 # two processes, each with its own copy
    a.update(1, state="working")
    b.update(2, state="destroyed")
    final = Ledger(path)
    assert final.get(1)["state"] == "working" and final.get(2)["state"] == "destroyed"


# ------------------------------------------------------------------ a machine stuck in set-up (one-run plan, repair 2)


def test_a_machine_still_in_set_up_thirty_minutes_after_launch_is_stuck():
    assert collect.stuck("bootstrap", launched=0.0, now=31 * 60) is True
    assert collect.stuck("bootstrap", launched=0.0, now=29 * 60) is False
    assert collect.stuck("qwen-tokens", launched=0.0, now=40 * 60) is True
    assert collect.stuck("runs", launched=0.0, now=10 * 3600) is False        # training, however long
    assert collect.stuck(None, launched=0.0, now=31 * 60) is True              # no stage line at all: never started
    assert collect.stuck("bootstrap", launched=None, now=31 * 60) is False     # not launched by the fleet: not ours to judge


def test_a_stuck_machines_queue_is_planned_again_from_its_config_files(tmp_path):
    (tmp_path / "configs" / "a").mkdir(parents=True)
    (tmp_path / "configs" / "a" / "run-1.yaml").write_text("x")
    (tmp_path / "configs" / "a" / "run-2.yaml").write_text("x")
    plan = collect.replacement_plan(["run-1", "run-2"], tmp_path, minutes=300)
    assert plan == {"minutes": 300, "queues": [["configs/a/run-1.yaml", "configs/a/run-2.yaml"]]}
    assert collect.replacement_plan(["run-1", "gone"], tmp_path, minutes=300) is None     # a config not found: a person decides
    assert collect.replacement_plan([], tmp_path, minutes=300) is None                    # a one-command machine has no queue


# ------------------------------------------------------------------ the laptop's disk (lost wave of 24 Nov)


def test_a_launch_is_refused_when_the_laptop_has_too_little_free_space():
    assert collect.enough_space(free_bytes=25 * 2**30) is True
    assert collect.enough_space(free_bytes=5 * 2**30) is False
    assert collect.enough_space(free_bytes=5 * 2**30, needed_gb=2) is True


def test_a_look_that_fails_on_the_laptop_is_reported_and_tried_again_instead_of_ending_the_collector():
    calls = []

    def look():
        calls.append(1)
        if len(calls) < 3:
            raise OSError(28, "No space left on device")
        return "done"
    lines = []
    assert collect.keep_trying(look, pause=0, report=lines.append) == "done"
    assert len(calls) == 3 and len(lines) == 2 and all("No space left" in line for line in lines)


def test_a_checkpoint_is_not_asked_for_when_the_collector_is_told_so(tmp_path):
    from lsae.ops import collect

    run = tmp_path / "runs" / "il06-joint-K1792-s42"
    run.mkdir(parents=True)
    (run / "final.json").write_text("{}")
    (run / "metrics.parquet").write_text("raw")
    assert collect.missing(tmp_path / "runs", [run.name], read_output="metrics.parquet") == [f"{run.name}: no checkpoint.pt"]
    assert collect.missing(tmp_path / "runs", [run.name], read_output="metrics.parquet", checkpoints=False) == []
    (run / "metrics.parquet").unlink()
    assert collect.missing(tmp_path / "runs", [run.name], read_output="metrics.parquet", checkpoints=False) == [f"{run.name}: no metrics.parquet"]
