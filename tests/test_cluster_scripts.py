"""The cluster's entry script, scripts/cluster/start_here.sh, run with stand-ins for the GPU tools and for the script
that does the work: what it starts, in which order, and what it refuses. No GPU, container or network is used."""

import os
import shutil
import stat
import subprocess
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
bash = shutil.which("bash")
pytestmark = pytest.mark.skipif(bash is None, reason="needs bash")

RUN_DAY = """#!/usr/bin/env bash
# a stand-in for scripts/cluster/run_day.sh: records how it was called and prints what the real one would
echo "$1" >> calls.txt
case "$1" in
  check)
    echo "CHECK OK il8 a-run: KL at K 1.6"
    [ "${STUB_CHECK:-ok}" = no14 ] || echo "CHECK OK il14 a-run: KL at K 1.0"
    echo "CHECK OK downstream il8 a-run: mmlu agreement 0.9"
    [ "${STUB_CHECK:-ok}" = nodown ] || echo "CHECK OK downstream il14 a-run: mmlu agreement 0.9"
    [ "${STUB_CHECK:-ok}" = nosave ] && echo "CHECK FAILED saving: results would stay on this machine" || echo "CHECK OK saving" ;;
  full) sleep "${STUB_SECONDS:-0.3}"; echo "all queues finished"; exit "${STUB_EXIT:-0}" ;;
  status) echo "done     a-run" ;;
  save) echo "saved" ;;
esac
"""

NVIDIA_SMI = """#!/usr/bin/env bash
# a stand-in for nvidia-smi: two GPUs of ${STUB_GPU_MB:-81559} MiB with ${STUB_USED_MB:-0} MiB in use
case "$*" in
  *index,name,memory.total,memory.used*) echo "0, Stub GPU, ${STUB_GPU_MB:-81559} MiB, ${STUB_USED_MB:-0} MiB"; echo "1, Stub GPU, ${STUB_GPU_MB:-81559} MiB, ${STUB_USED_MB:-0} MiB" ;;
  *memory.total*) echo "${STUB_GPU_MB:-81559}"; echo "${STUB_GPU_MB:-81559}" ;;
  *memory.used*) echo "${STUB_USED_MB:-0}"; echo "${STUB_USED_MB:-0}" ;;
esac
"""

DF = """#!/usr/bin/env bash
printf ' Avail\\n %sG\\n' "${STUB_FREE_GB:-500}"
"""


def executable(path: Path, text: str) -> None:
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def checkout(tmp_path):
    """A stand-in checkout: the real start_here.sh beside a recording run_day.sh, with a token in .env."""
    repo = tmp_path / "repo"
    (repo / "scripts" / "cluster").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "cluster" / "start_here.sh", repo / "scripts" / "cluster" / "start_here.sh")
    executable(repo / "scripts" / "cluster" / "run_day.sh", RUN_DAY)
    (repo / ".env").write_text("HF_TOKEN=not-a-real-token\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    executable(tools / "nvidia-smi", NVIDIA_SMI)
    executable(tools / "df", DF)
    return repo, tools


def start(checkout, *args: str, **env: str) -> subprocess.CompletedProcess:
    repo, tools = checkout
    environment = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "LSAE_ENGINE": "host", **env}
    return subprocess.run([bash, "scripts/cluster/start_here.sh", *args], cwd=repo, env=environment, capture_output=True, text=True, timeout=60)


def calls(checkout) -> list[str]:
    path = checkout[0] / "calls.txt"
    return path.read_text().split() if path.exists() else []


def test_the_check_alone_runs_the_check_and_records_that_it_passed(checkout):
    done = start(checkout, "check")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls(checkout) == ["check"]
    assert (checkout[0] / "logs" / "check2-passed").exists()
    assert "CHECK OK saving" in done.stdout


@pytest.mark.parametrize("failing", ["nosave", "no14", "nodown"])
def test_nothing_is_started_when_any_part_of_the_check_fails(checkout, failing):
    done = start(checkout, STUB_CHECK=failing)
    assert done.returncode == 1
    assert "Nothing was started" in done.stdout
    assert calls(checkout) == ["check"] and not (checkout[0] / "logs" / "check2-passed").exists()


def test_no_argument_checks_then_starts_the_runs_in_the_background_and_returns(checkout):
    began = time.time()
    done = start(checkout, STUB_SECONDS="2")
    assert done.returncode == 0, done.stdout + done.stderr
    assert time.time() - began < 2 and "It needs no terminal" in done.stdout
    for _ in range(100):
        if (checkout[0] / "logs" / "day.log").exists() and "all queues finished" in (checkout[0] / "logs" / "day.log").read_text():
            break
        time.sleep(0.1)
    assert calls(checkout) == ["check", "full"]
    assert "all queues finished" in (checkout[0] / "logs" / "day.log").read_text()


def test_foreground_stays_until_the_runs_end_returns_their_status_and_does_not_repeat_a_passed_check(checkout):
    done = start(checkout, "foreground", STUB_SECONDS="1")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls(checkout) == ["check", "full"]                         # the runs had ended when the script returned
    assert "all queues finished" in (checkout[0] / "logs" / "day.log").read_text() and "the runs ended (exit status 0)" in done.stdout
    again = start(checkout, "foreground", STUB_EXIT="7")
    assert again.returncode == 7 and "not repeated" in again.stdout
    assert calls(checkout) == ["check", "full", "full"]


def test_the_short_commands_go_to_the_working_script_and_start_nothing(checkout):
    assert "done     a-run" in start(checkout, "status").stdout
    assert "saved" in start(checkout, "save").stdout
    assert calls(checkout) == ["status", "save"]


@pytest.mark.parametrize("change, message", [({"STUB_GPU_MB": "40000"}, "under 80 GB"), ({"LSAE_ENGINE": "podman"}, "LSAE_ENGINE")])
def test_a_machine_that_cannot_hold_the_runs_or_an_unknown_engine_is_refused(checkout, change, message):
    done = start(checkout, **change)
    assert done.returncode == 1 and message in done.stdout
    assert calls(checkout) == []


def test_without_a_token_nothing_runs_because_results_could_not_leave_the_machine(checkout):
    (checkout[0] / ".env").unlink()
    done = start(checkout)
    assert done.returncode == 1 and "no HF_TOKEN" in done.stdout
    assert calls(checkout) == []


def test_an_unknown_command_prints_the_usage_and_starts_nothing(checkout):
    done = start(checkout, "full")
    assert done.returncode == 1 and "usage:" in done.stdout
    assert calls(checkout) == []


def test_status_gives_each_run_one_state_and_a_summary_line_that_says_when_all_are_done(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "cluster").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "cluster" / "run_day.sh", repo / "scripts" / "cluster" / "run_day.sh")
    (repo / "logs").mkdir()

    def status() -> list[str]:
        done = subprocess.run([bash, "scripts/cluster/run_day.sh", "status"], cwd=repo, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return done.stdout.splitlines()

    assert status() == ["SUMMARY no list yet: the runs have not been started (logs/configs.txt is missing)"]
    names = ["il8-a-K1-s0", "il8-b-K1-s0", "il8-c-K1-s0", "il8-d-K1-s0", "il8-e-K1-s0"]
    (repo / "logs" / "configs.txt").write_text("".join(f"configs/cluster2/{n}.yaml\n" for n in names))
    for n in names[:4]:
        (repo / "runs" / n).mkdir(parents=True)
        (repo / "runs" / n / "metrics.jsonl").write_text('{"step": 7, "kl": 1.0}\n')
    (repo / "runs" / names[0] / "final.json").write_text("{}\n")                       # a: finished, downstream tasks included
    (repo / "runs" / names[0] / "behaviour.json").write_text("{}\n")
    old = time.time() - 3 * 3600                                                       # c: begun, then nothing for three hours
    os.utime(repo / "runs" / names[2] / "metrics.jsonl", (old, old))
    (repo / "logs" / "queue-gpu0.log").write_text(f"2026-12-09T00:00:00Z start {names[3]}\n2026-12-09T00:01:00Z FAILED {names[3]}\n")   # d: failed
    lines = status()
    assert [line.split()[0] for line in lines[:5]] == ["done", "running", "stopped", "failed", "waiting"]
    assert '"step": 7' in lines[1] and f"logs/{names[3]}.log" in lines[3]
    assert lines[5] == "SUMMARY 5 runs: 1 done, 1 running, 1 failed, 1 stopped, 1 waiting"
    for n in names:
        (repo / "runs" / n).mkdir(parents=True, exist_ok=True)
        (repo / "runs" / n / "final.json").write_text("{}\n")
    # trained and scored is not done: the downstream tasks are part of a run here
    (repo / "runs" / names[1] / "checkpoint.pt").write_text("x")
    lines = status()
    assert lines[0].startswith("done") and lines[1].startswith("running") and "downstream" in lines[1]
    assert lines[4].startswith("failed") and "checkpoint is gone" in lines[4]
    assert lines[-1].startswith("SUMMARY 5 runs: 1 done, 1 running, 3 failed")
    for n in names:
        (repo / "runs" / n / "behaviour.json").write_text("{}\n")
    assert status()[-1] == "SUMMARY 5 runs: all done"
    env = {**os.environ, "LSAE_DOWNSTREAM": "0"}
    for n in names[1:]:
        (repo / "runs" / n / "behaviour.json").unlink()
    done = subprocess.run([bash, "scripts/cluster/run_day.sh", "status"], cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    assert done.stdout.splitlines()[-1] == "SUMMARY 5 runs: all done"


def test_the_instruction_names_only_commands_and_files_that_exist():
    """scripts/cluster/README.md is what another person's agent follows: every path it names is in the repository and
    every start_here.sh command it gives is one the script accepts."""
    import re
    text = (ROOT / "scripts" / "cluster" / "README.md").read_text()
    for path in set(re.findall(r"`((?:scripts|src|plans|runs|configs|tests)/[\w./-]+)`", text)):
        assert (ROOT / path).exists() or path.startswith(("runs/<", "configs/cluster2")), path
    script = (ROOT / "scripts" / "cluster" / "start_here.sh").read_text()
    accepted = set(re.search(r"all\|([a-z|]+)\) ;;", script).group(1).split("|"))
    for command in set(re.findall(r"start_here\.sh ([a-z]+)", text)):
        assert command in accepted, command
    # the number of runs it promises is the number the plan lists
    import importlib.util
    spec = importlib.util.spec_from_file_location("cluster_plan", ROOT / "scripts" / "cluster" / "plan.py")
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    names = [c["run"]["name"] for c in plan.ordered(20000)]
    left = [n for n in names if n not in plan.done()]
    assert int(re.search(r"\*\*(\d+) training runs\*\*", text).group(1)) == len(left)
    assert f"The full list has {len(names)} runs" in text and ("none\nat the moment" in text or "none at the moment" in text) == (len(left) == len(names))
    sweep = [n for n in left if n.rsplit("-K", 1)[1].split("-")[0] in ("1152", "9216", "1280", "10240")]      # 32 and 256 a layer
    assert f"All {len(left)} runs are wanted" in text
    assert f"neurons a layer ({len(left) - len(sweep)} runs)" in text and f"32 and 256 ({len(sweep)} runs)" in text
    rows = [int(a) + int(b or 0) for a, b in re.findall(r"^\| \d \| (\d+)(?: \+ (\d+))? \|", text, flags=re.M)]
    assert sum(rows) == len(left) and sum(rows[-2:]) == len(sweep)
    assert (ROOT / "scripts" / "cluster" / "CLAUDE.md").read_text().count("scripts/cluster/README.md") >= 1
