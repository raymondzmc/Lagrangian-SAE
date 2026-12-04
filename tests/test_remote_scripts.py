"""The rented-machine scripts that bring runs back (scripts/remote/fetch.sh and merge_runs.sh). Kept apart from
test_scripts.py so that the anonymised code archive, which leaves those scripts out, can leave these tests out too."""

import json
import subprocess
import sys
from pathlib import Path

from test_scripts import ROOT, merge, run_dir


def test_fetched_runs_are_added_and_unfinished_ones_are_refreshed(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    run_dir(staging, "t1-A-k16-s42", final={"run": "t1-A-k16-s42", "steps": 37500})
    run_dir(staging, "t1-A-k64-s42", metrics="{}\n{}\n")            # still running on the machine
    run_dir(dest, "t1-A-k64-s42", metrics="{}\n")                   # fetched earlier, half as far
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert json.loads((dest / "t1-A-k16-s42" / "final.json").read_text())["steps"] == 37500
    assert (dest / "t1-A-k64-s42" / "metrics.jsonl").read_text() == "{}\n{}\n"
    assert "new finished runs: 1 (t1-A-k16-s42)" in result.stdout


def test_a_finished_local_run_is_never_replaced_by_a_different_one_of_the_same_name(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    run_dir(staging, "timing-A", final={"run": "timing-A", "train_seconds": 317.6})
    run_dir(staging, "timing-TopK", final={"run": "timing-TopK", "train_seconds": 273.0})
    run_dir(dest, "timing-A", final={"run": "timing-A", "train_seconds": 485.9}, metrics="old\n")
    result = merge(staging, dest)
    assert result.returncode == 1
    assert "timing-A" in result.stderr and "differs" in result.stderr
    assert json.loads((dest / "timing-A" / "final.json").read_text())["train_seconds"] == 485.9   # untouched
    assert (dest / "timing-A" / "metrics.jsonl").read_text() == "old\n"
    assert (dest / "timing-TopK" / "final.json").exists()                                       # the rest still arrives


def test_fetching_the_same_finished_run_twice_is_not_a_conflict(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    final = {"run": "timing-A", "train_seconds": 317.6}
    run_dir(staging, "timing-A", final=final)
    run_dir(dest, "timing-A", final=final)
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert "new finished runs: 0" in result.stdout


def test_a_later_fetch_adds_the_checkpoint_of_a_finished_run_already_here(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    final = {"run": "timing-A", "train_seconds": 317.6}
    run_dir(staging, "timing-A", final=final)
    (staging / "timing-A" / "checkpoint.pt").write_text("weights")
    run_dir(dest, "timing-A", final=final, metrics="kept\n")
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert (dest / "timing-A" / "checkpoint.pt").read_text() == "weights"
    assert (dest / "timing-A" / "metrics.jsonl").read_text() == "kept\n"   # nothing already here is replaced


def test_fetch_brings_runs_and_keeps_each_machines_logs_apart(tmp_path):
    """fetch.sh end to end, with ``ssh`` replaced by a stand-in that runs the remote command here."""
    machine, laptop, fake_bin = tmp_path / "machine", tmp_path / "laptop", tmp_path / "bin"
    run_dir(machine / "runs", "t1-A-k16-s42", final={"run": "t1-A-k16-s42"})
    (machine / "runs" / "t1-A-k16-s42" / "checkpoint.pt").write_text("large")
    (machine / "logs").mkdir()
    (machine / "logs" / "queue.log").write_text("2026-11-12T08:00:00Z start t1-A-k16-s42\n")
    laptop.mkdir()
    fake_bin.mkdir()
    (fake_bin / "ssh").write_text('#!/bin/bash\nexec bash -c "${@: -1}"\n')
    (fake_bin / "ssh").chmod(0o755)
    env = {"PATH": f"{fake_bin}:/usr/bin:/bin", "LSAE_SSH_OPTIONS": "-F unused"}
    result = subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "fetch.sh"), "2222", "10.0.0.1", str(machine)],
                            capture_output=True, text=True, cwd=laptop, env=env)
    assert result.returncode == 0, result.stderr
    assert (laptop / "runs" / "t1-A-k16-s42" / "final.json").exists()
    assert not (laptop / "runs" / "t1-A-k16-s42" / "checkpoint.pt").exists()   # only with --checkpoints
    assert (laptop / "logs" / "remote" / "10.0.0.1-2222" / "queue.log").read_text().startswith("2026-11-12T08:00:00Z")
    assert "new finished runs: 1 (t1-A-k16-s42)" in result.stdout

    # a machine that has not written anything yet is not an error
    empty = tmp_path / "fresh"
    empty.mkdir()
    again = subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "fetch.sh"), "2223", "10.0.0.2", str(empty)],
                           capture_output=True, text=True, cwd=laptop, env=env)
    assert again.returncode == 0, again.stderr
    assert "new finished runs: 0" in again.stdout


def test_fetch_with_checkpoints_does_not_ask_again_for_a_checkpoint_already_here(tmp_path):
    machine, laptop, fake_bin = tmp_path / "machine", tmp_path / "laptop", tmp_path / "bin"
    for name in ("t1-A-k16-s42", "t1-A-k64-s42"):
        run_dir(machine / "runs", name, final={"run": name})
        (machine / "runs" / name / "checkpoint.pt").write_text("weights of " + name)
    (machine / "logs").mkdir()
    run_dir(laptop / "runs", "t1-A-k16-s42", final={"run": "t1-A-k16-s42"})
    (laptop / "runs" / "t1-A-k16-s42" / "checkpoint.pt").write_text("already here")
    fake_bin.mkdir()
    # the stand-in for ssh records the command it was asked to run, then runs it
    (fake_bin / "ssh").write_text(f'#!/bin/bash\necho "${{@: -1}}" >> {tmp_path}/asked\nexec bash -c "${{@: -1}}"\n')
    (fake_bin / "ssh").chmod(0o755)
    env = {"PATH": f"{fake_bin}:/usr/bin:/bin"}
    result = subprocess.run(["bash", str(ROOT / "scripts" / "remote" / "fetch.sh"), "2222", "10.0.0.1", str(machine),
                             "--checkpoints"], capture_output=True, text=True, cwd=laptop, env=env)
    assert result.returncode == 0, result.stderr
    assert (laptop / "runs" / "t1-A-k64-s42" / "checkpoint.pt").read_text() == "weights of t1-A-k64-s42"
    assert (laptop / "runs" / "t1-A-k16-s42" / "checkpoint.pt").read_text() == "already here"
    asked = (tmp_path / "asked").read_text()
    assert "--exclude=runs/t1-A-k16-s42/checkpoint.pt" in asked and "t1-A-k64-s42/checkpoint.pt" not in asked


# ------------------------------------------------------------------ token files for a machine that runs one command


def _tokens_for(tmp_path, files, existing=()):
    """Run tokens_for.sh in a scratch repository whose python is a stub that records its arguments and writes the file."""
    import os
    import subprocess
    from pathlib import Path
    root = Path(__file__).parents[1]
    (tmp_path / "data" / "tokens").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    for name in existing:
        (tmp_path / "data" / "tokens" / name).write_text("x")
    stub = tmp_path / "python"
    stub.write_text('#!/usr/bin/env bash\necho "$@" >> calls.txt\nwhile [ $# -gt 0 ]; do if [ "$1" = "--out" ]; then touch "$2"; fi; shift; done\n')
    stub.chmod(0o755)
    result = subprocess.run(["bash", str(root / "scripts" / "remote" / "tokens_for.sh"), *files], cwd=tmp_path, capture_output=True,
                            text=True, env={**os.environ, "LSAE_PYTHON": str(stub)})
    calls = (tmp_path / "calls.txt").read_text().splitlines() if (tmp_path / "calls.txt").exists() else []
    return result, calls


def test_a_qwen_config_gets_the_gpt2_file_built_first_and_then_its_own(tmp_path):
    (tmp_path / "a.yaml").write_text("data:\n  token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy\n")
    result, calls = _tokens_for(tmp_path, ["a.yaml"])
    assert result.returncode == 0, result.stderr
    assert len(calls) == 2 and "--contexts 303000" in calls[0] and "openwebtext-gpt2-s42.npy" in calls[0]
    assert "--tokenizer qwen2.5" in calls[1] and "--context-length 256" in calls[1] and "--contexts 43000" in calls[1]


def test_files_already_on_the_machine_are_not_built_again_and_a_command_naming_no_file_builds_nothing(tmp_path):
    (tmp_path / "a.yaml").write_text("token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy\ntoken_file: data/tokens/openwebtext-gpt2-s42.npy\n")
    result, calls = _tokens_for(tmp_path, ["a.yaml", "missing.yaml"], existing=["openwebtext-qwen2.5-c256-s42.npy", "openwebtext-gpt2-s42.npy"])
    assert result.returncode == 0 and calls == []
    (tmp_path / "b.sh").write_text("echo nothing here\n")
    result, calls = _tokens_for(tmp_path / "second", [str(tmp_path / "b.sh")]) if (tmp_path / "second").mkdir() is None else (None, None)
    assert result.returncode == 0 and calls == []


def test_the_script_job_builds_the_tokens_its_command_and_its_sent_runs_need():
    from pathlib import Path
    text = (Path(__file__).parents[1] / "scripts" / "remote" / "script.sh").read_text()
    assert "tokens_for.sh" in text and "runs/*/config.yaml" in text and text.index("tokens_for.sh") < text.index("start script")


def test_what_is_written_by_hand_in_an_unfinished_run_survives_the_merge(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    run_dir(staging, "il06-joint-K4312-s42", final={"run": "il06-joint-K4312-s42"})
    (staging / "il06-joint-K4312-s42" / "hypothesis.md").write_text("the copy shipped to the machine\n")
    (staging / "il06-joint-K4312-s42" / "metrics.parquet").write_text("raw\n")
    local = run_dir(dest, "il06-joint-K4312-s42", metrics="stale\n")        # no final.json here yet
    (local / "hypothesis.md").write_text("written before the run\n")
    (local / "plots").mkdir()
    (local / "plots" / "kl.png").write_text("png\n")
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert (local / "hypothesis.md").read_text() == "written before the run\n" and (local / "plots" / "kl.png").exists()
    assert (local / "metrics.jsonl").read_text() == "{}\n" and (local / "metrics.parquet").read_text() == "raw\n"
    assert (local / "final.json").exists() and "new finished runs: 1" in result.stdout


def test_a_folder_the_machine_only_has_a_shipped_hypothesis_for_is_not_a_run_of_that_machine(tmp_path):
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    (staging / "il06-mask-K4312-s42").mkdir(parents=True)
    (staging / "il06-mask-K4312-s42" / "hypothesis.md").write_text("shipped\n")       # another machine ran this one
    run_dir(staging, "il06-joint-K4312-s42", final={"run": "il06-joint-K4312-s42"})
    local = run_dir(dest, "il06-mask-K4312-s42", final={"run": "il06-mask-K4312-s42"})
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert (local / "final.json").exists() and "new finished runs: 1 (il06-joint-K4312-s42)" in result.stdout


def test_a_folder_of_evaluation_results_only_gains_files(tmp_path):
    """Fixed-KL task, 4 Dec: a second evaluation written into the same folder must not delete the first's files."""
    staging, dest = tmp_path / "staging", tmp_path / "runs"
    (dest / "refs").mkdir(parents=True)
    (dest / "refs" / "behaviour.json").write_text("{\"first\": 1}\n")
    (staging / "refs").mkdir(parents=True)
    (staging / "refs" / "bos-behaviour.json").write_text("{\"second\": 2}\n")
    result = merge(staging, dest)
    assert result.returncode == 0, result.stderr
    assert (dest / "refs" / "behaviour.json").read_text() == "{\"first\": 1}\n"
    assert (dest / "refs" / "bos-behaviour.json").read_text() == "{\"second\": 2}\n"
