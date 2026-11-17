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
