"""The cluster's entry script, scripts/cluster/start_here.sh, run with stand-ins for the GPU tools and for the script
that does the work: what it starts, in which order, and what it refuses. No GPU, container or network is used."""

import sys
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
  full) [ "${STUB_NOSTART:-}" = 1 ] && { echo "environment failed"; exit 1; }
        echo "2026-12-09T00:00:00Z GPU 0: 1 runs, first a-run"; sleep "${STUB_SECONDS:-0.3}"; echo "all queues finished"; exit "${STUB_EXIT:-0}" ;;
  status) echo "done     a-run" ;;
  save) echo "saved" ;;
esac
"""

NVIDIA_SMI = """#!/usr/bin/env bash
# a stand-in for nvidia-smi: GPU 0 of ${STUB_GPU_MB:-81559} MiB and GPU 1 of ${STUB_GPU1_MB:-81559}, ${STUB_USED_MB:-0} MiB in use;
# "-i 0" shows the first only, "-L" lists them
one=1
case "$*" in *"-i 0 "*) one=0 ;; esac
case "$*" in
  -L) echo "GPU 0: Stub"; echo "GPU 1: Stub" ;;
  *index,name,memory.total,memory.used*) echo "0, Stub GPU, ${STUB_GPU_MB:-81559} MiB, ${STUB_USED_MB:-0} MiB"; [ $one = 1 ] && echo "1, Stub GPU, ${STUB_GPU1_MB:-81559} MiB, ${STUB_USED_MB:-0} MiB" ;;
  *memory.total*) echo "${STUB_GPU_MB:-81559}"; [ $one = 1 ] && echo "${STUB_GPU1_MB:-81559}" ;;
  *memory.used*) echo "${STUB_USED_MB:-0}"; [ $one = 1 ] && echo "${STUB_USED_MB:-0}" ;;
esac
exit 0
"""

DF = """#!/usr/bin/env bash
# a stand-in for "df -Pk .": ${STUB_FREE_GB:-900} GB available
echo "Filesystem 1024-blocks Used Available Capacity Mounted on"
echo "/dev/stub 9999999999 1 $(( ${STUB_FREE_GB:-900} * 1048576 )) 1% /"
"""

DOCKER = """#!/usr/bin/env bash
echo "$*" >> "$STUB_DOCKER_LOG"
exit 1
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
    executable(tools / "docker", DOCKER)
    return repo, tools


def start(checkout, *args: str, **env: str) -> subprocess.CompletedProcess:
    repo, tools = checkout
    environment = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "LSAE_ENGINE": "host",
                   "STUB_DOCKER_LOG": str(tools / "docker-calls.txt"), **env}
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
    done = start(checkout, STUB_SECONDS="8")
    assert done.returncode == 0, done.stdout + done.stderr
    assert "It needs no terminal" in done.stdout and "the queues are running" in done.stdout
    assert "all queues finished" not in (checkout[0] / "logs" / "day.log").read_text()      # it returned while the runs were going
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


@pytest.mark.parametrize("change, message", [({"STUB_GPU_MB": "40000"}, "under 80 GB"), ({"STUB_GPU1_MB": "40000"}, "under 80 GB"),
                                             ({"LSAE_ENGINE": "podman"}, "LSAE_ENGINE")])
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


def test_a_gpu_that_is_too_small_can_be_left_out_by_naming_the_ones_to_use(checkout):
    done = start(checkout, "check", STUB_GPU1_MB="40000", LSAE_GPUS="0")
    assert done.returncode == 0, done.stdout + done.stderr
    assert calls(checkout) == ["check"]


def test_a_second_start_is_refused_while_the_runs_are_being_driven(checkout):
    (checkout[0] / "logs").mkdir(exist_ok=True)
    (checkout[0] / "logs" / "day.alive").write_text("")          # the driver touches it every minute
    for mode in ((), ("foreground",), ("check",)):
        done = start(checkout, *mode)
        assert done.returncode == 1 and "already going" in done.stdout and "Nothing was started" in done.stdout
    assert calls(checkout) == []
    old = time.time() - 600                                       # a driver that died ten minutes ago does not block
    os.utime(checkout[0] / "logs" / "day.alive", (old, old))
    assert start(checkout, "check").returncode == 0


def test_the_start_reports_failure_when_the_runs_die_before_their_queues_begin(checkout):
    done = start(checkout, STUB_NOSTART="1")
    assert done.returncode == 1 and "the runs did not start" in done.stdout and "environment failed" in done.stdout
    assert calls(checkout) == ["check", "full"]


def test_the_engine_of_the_first_start_is_remembered_for_the_short_commands(checkout):
    assert start(checkout, "check").returncode == 0
    assert (checkout[0] / "logs" / "engine").read_text().strip() == "host"
    (checkout[0] / "logs" / "day.alive").write_text("")
    stopped = start(checkout, "stop", LSAE_ENGINE="")             # docker is on the path here; the remembered choice wins
    assert stopped.returncode == 0 and "nothing of this job was running on this machine" in stopped.stdout
    assert not (checkout[1] / "docker-calls.txt").exists() and not (checkout[0] / "logs" / "day.alive").exists()
    assert "saved" in start(checkout, "save", LSAE_ENGINE="").stdout
    assert not (checkout[1] / "docker-calls.txt").exists()


# ------------------------------------------------------------------ the script that does the work, scripts/cluster/run_day.sh

PYTHON = """#!/usr/bin/env bash
# a stand-in for the environment's python: the list, the downstream tasks, the upload; anything else succeeds
case "$1" in
  scripts/cluster/plan.py) for n in $STUB_RUNS; do echo "configs/cluster2/$n.yaml"; done ;;
  scripts/behaviour.py)
    for last; do :; done                                   # the run's folder is the last argument
    case " $* " in *" --quick "*) out=quick-behaviour.json ;; *) out=behaviour.json ;; esac
    case "$last" in *"${STUB_FAIL_DOWNSTREAM:-nothing}"*) echo "downstream broke"; exit 1 ;; esac
    echo "$*" >> downstream-calls.txt
    case " $* " in *" --batch-tokens 1024 "*) ;; *) [ "${STUB_OOM:-}" = 1 ] && { echo "torch.OutOfMemoryError: CUDA out of memory."; exit 1; } ;; esac
    echo '{"benchmarks": {}, "seconds": 1}' > "$last/$out" ;;
  scripts/cluster/save.py) case " $* " in *" --every "*) exec sleep 300 ;; *) echo "saved to the private dataset repository stub/lsae-cluster" ;; esac ;;
  *) cat > /dev/null 2>&1 < /dev/stdin || true ;;
esac
exit 0
"""

QUEUE = """#!/usr/bin/env bash
# a stand-in for scripts/remote/queue.sh: a run "trains" at once, unless its name is in STUB_FAIL
for config in "$@"; do
  name="$(basename "$config" .yaml)"
  if [ -f "runs/$name/final.json" ]; then echo "2026-12-09T00:00:00Z skip $name"; continue; fi
  echo "2026-12-09T00:00:00Z start $name"
  mkdir -p "runs/$name" logs
  echo '{"step": 0, "kl": 5.0}' > "runs/$name/metrics.jsonl"
  echo "output of $name on GPU $CUDA_VISIBLE_DEVICES" > "logs/$name.log"
  case " ${STUB_FAIL:-} " in *" $name "*) echo "2026-12-09T00:00:00Z FAILED $name"; continue ;; esac
  echo x > "runs/$name/checkpoint.pt"; echo '{}' > "runs/$name/final.json"
  echo "2026-12-09T00:00:00Z done $name"
done
echo "2026-12-09T00:00:00Z queue finished"
"""

RUNS = ["il8-a-K1-s0", "il14-b-K1-s0", "il8-c-K1-s0", "il14-d-K1-s0", "il8-e-K1-s0"]


@pytest.fixture
def work(tmp_path):
    """A stand-in checkout around the real run_day.sh: every program it calls is a recording stand-in."""
    repo = tmp_path / "repo"
    for folder in ("scripts/cluster", "scripts/remote", ".venv/bin", "logs", "data/behaviour"):
        (repo / folder).mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "cluster" / "run_day.sh", repo / "scripts" / "cluster" / "run_day.sh")
    executable(repo / ".venv" / "bin" / "python", PYTHON)
    executable(repo / "scripts" / "remote" / "queue.sh", QUEUE)
    for name in ("bootstrap.sh", "tokens_for.sh", "threads.sh"):
        executable(repo / "scripts" / "remote" / name, "#!/usr/bin/env bash\nexit 0\n" if name != "threads.sh" else "# nothing\n")
    (repo / "data" / "behaviour" / "manifest.json").write_text("{}\n")
    tools = tmp_path / "tools"
    tools.mkdir()
    executable(tools / "nvidia-smi", NVIDIA_SMI)
    executable(tools / "df", DF)
    return repo, tools


def day(work, *args: str, **env: str) -> subprocess.CompletedProcess:
    repo, tools = work
    environment = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "STUB_RUNS": " ".join(RUNS), "LSAE_STAGGER_SECONDS": "0",
                   "LSAE_KEEP_CHECKPOINTS": "0", "HF_HOME": str(repo / ".cache"), **env}
    environment.pop("CUDA_VISIBLE_DEVICES", None)
    environment.update({k: v for k, v in env.items()})
    return subprocess.run([bash, "scripts/cluster/run_day.sh", *args], cwd=repo, env=environment, capture_output=True, text=True, timeout=120)


def test_the_driver_takes_every_run_to_its_downstream_scores_one_queue_a_gpu(work):
    repo = work[0]
    done = day(work, "full")
    assert done.returncode == 0, done.stdout + done.stderr
    for n in RUNS:
        assert (repo / "runs" / n / "final.json").exists() and (repo / "runs" / n / "behaviour.json").exists()
        assert not (repo / "runs" / n / "checkpoint.pt").exists()            # deleted only once the downstream scores are there
    first, second = (repo / "logs" / "queue-gpu0.log").read_text(), (repo / "logs" / "queue-gpu1.log").read_text()
    assert [n for n in RUNS if f"done {n}" in first] == RUNS[0::2] and [n for n in RUNS if f"done {n}" in second] == RUNS[1::2]   # dealt in turn
    assert all(f"done downstream {n}" in first + second for n in RUNS)
    assert "all queues finished" in done.stdout and "saved" in done.stdout and (repo / "results.tgz").exists()
    assert not (repo / "logs" / "day.alive").exists()                         # the driver's sign of life goes with it
    for n in RUNS:
        shutil.rmtree(repo / "runs" / n)
    assert day(work, "full", LSAE_KEEP_CHECKPOINTS="").returncode == 0        # asked for nothing: checkpoints are still deleted
    assert not any((repo / "runs" / n / "checkpoint.pt").exists() for n in RUNS)
    for n in RUNS:
        shutil.rmtree(repo / "runs" / n)
    assert day(work, "full", LSAE_KEEP_CHECKPOINTS="1").returncode == 0       # asked to keep them
    assert all((repo / "runs" / n / "checkpoint.pt").exists() for n in RUNS)
    lines = day(work, "status").stdout.splitlines()
    assert lines[-2] == "SUMMARY 5 runs: all done" and lines[-1].startswith("DRIVER not running")


def test_downstream_tasks_that_run_out_of_gpu_memory_are_tried_once_more_with_smaller_batches(work):
    repo = work[0]
    assert day(work, "full", STUB_OOM="1").returncode == 0
    assert all((repo / "runs" / n / "behaviour.json").exists() for n in RUNS)
    assert "once more with smaller batches" in (repo / "logs" / "queue-gpu0.log").read_text()
    assert len(list((repo / "logs" / "history").glob(f"downstream-{RUNS[0]}.*.log"))) == 1          # the failed pass's output is kept
    made = (repo / "downstream-calls.txt").read_text().splitlines()
    assert all("--batch-tokens 4096" in c for c in made if "il8-" in c and "1024" not in c)      # the large models start below the default
    assert all("--batch-tokens 2048" in c for c in made if "il14-" in c and "1024" not in c)


def test_only_the_gpus_named_or_given_by_the_scheduler_are_used(work):
    repo = work[0]
    assert day(work, "full", LSAE_GPUS="1").returncode == 0
    assert not (repo / "logs" / "queue-gpu0.log").exists() and all(f"done {n}" in (repo / "logs" / "queue-gpu1.log").read_text() for n in RUNS)
    assert all("on GPU 1" in (repo / "logs" / f"{n}.log").read_text() for n in RUNS)
    for n in RUNS:
        shutil.rmtree(repo / "runs" / n)
    assert day(work, "full", CUDA_VISIBLE_DEVICES="0").returncode == 0        # what a scheduler sets for its job
    assert all("on GPU 0" in (repo / "logs" / f"{n}.log").read_text() for n in RUNS)


def test_failures_are_counted_across_starts_and_a_run_set_aside_is_not_started_again(work):
    repo = work[0]
    assert day(work, "full", STUB_FAIL=RUNS[2], STUB_FAIL_DOWNSTREAM=RUNS[3]).returncode == 0
    lines = day(work, "status").stdout.splitlines()
    assert lines[2].startswith(f"failed     {RUNS[2]}  (attempt 1; logs/{RUNS[2]}.log)")
    assert lines[3].startswith(f"failed     {RUNS[3]}") and "downstream tasks failed" in lines[3]
    assert (repo / "runs" / RUNS[3] / "checkpoint.pt").exists()                # kept for another try at the downstream tasks
    assert lines[-2] == "SUMMARY 5 runs: 3 done, 0 running, 2 failed, 0 stopped, 0 waiting, 0 set aside"
    assert day(work, "full", STUB_FAIL=RUNS[2]).returncode == 0               # the second start: the downstream tasks alone for one, the other fails again
    lines = day(work, "status").stdout.splitlines()
    assert lines[2].startswith(f"failed     {RUNS[2]}  (attempt 2;") and lines[3].startswith("done")
    assert len(list((repo / "logs" / "history").glob(f"{RUNS[2]}.*.log"))) == 1 and len(list((repo / "logs" / "history").glob("queue-gpu0.*.log"))) == 1
    (repo / "logs" / "skip.txt").write_text(RUNS[2] + "\n")
    done = day(work, "full")                                                    # it would train now, and is not started
    assert f"set aside (logs/skip.txt): {RUNS[2]}" in done.stdout and not (repo / "runs" / RUNS[2] / "final.json").exists()
    lines = day(work, "status").stdout.splitlines()
    assert lines[2].startswith("set aside") and lines[-2] == "SUMMARY 5 runs: 4 done, 0 running, 0 failed, 0 stopped, 0 waiting, 1 set aside"


def test_a_run_is_not_started_on_a_disk_too_full_for_its_checkpoint(work):
    repo = work[0]
    assert day(work, "full", STUB_FREE_GB="5").returncode == 0
    assert not any((repo / "runs" / n / "final.json").exists() for n in RUNS)
    assert "not started: 5 GB free" in (repo / "logs" / f"{RUNS[0]}.log").read_text()
    assert day(work, "status").stdout.splitlines()[-2].startswith("SUMMARY 5 runs: 0 done, 0 running, 5 failed")


def test_a_second_driver_and_an_unknown_argument_start_nothing(work):
    repo = work[0]
    (repo / "logs" / "day.alive").write_text("")
    for mode in ("full", "check"):
        done = day(work, mode)
        assert done.returncode == 1 and "already being driven" in done.stdout
    (repo / "logs" / "day.alive").unlink()
    for argument in ((), ("--help",), ("stop",), ("fulll",)):
        done = day(work, *argument)
        assert done.returncode == 1 and "usage:" in done.stdout and "Nothing was started" in done.stdout
    assert not (repo / "runs").exists() and not (repo / "logs" / "configs.txt").exists()


def test_the_check_trains_and_scores_under_its_own_names_and_moves_what_it_wrote_aside(work):
    repo = work[0]
    names = ["il8-a-check-K1-s0", "il14-b-check-K1-s0"]
    done = day(work, "check", STUB_RUNS=" ".join(names))
    assert done.returncode == 0, done.stdout + done.stderr
    for n in names:
        assert f"done downstream {n}" in done.stdout and f"CHECK FAILED downstream" not in done.stdout
        assert (repo / "runs-check" / n / "final.json").exists() and (repo / "runs-check" / n / "quick-behaviour.json").exists()
        assert not (repo / "runs" / n / "final.json").exists()
    assert "CHECK OK saving" in done.stdout


def test_status_tells_a_run_under_way_from_one_that_was_interrupted_by_the_drivers_sign_of_life(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "cluster").mkdir(parents=True)
    shutil.copy(ROOT / "scripts" / "cluster" / "run_day.sh", repo / "scripts" / "cluster" / "run_day.sh")
    (repo / "logs").mkdir()

    def status(**env: str) -> list[str]:
        done = subprocess.run([bash, "scripts/cluster/run_day.sh", "status"], cwd=repo, env={**os.environ, **env}, capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, done.stderr
        return done.stdout.splitlines()

    assert status() == ["SUMMARY no list yet: the runs have not been started (logs/configs.txt is missing or empty)"]
    (repo / "logs" / "configs.txt").write_text("")
    assert status()[0].startswith("SUMMARY no list yet")                       # an empty list is not "all done"
    names = ["il8-a-K1-s0", "il8-b-K1-s0", "il8-c-K1-s0", "il8-d-K1-s0", "il8-e-K1-s0"]
    (repo / "logs" / "configs.txt").write_text("".join(f"configs/cluster2/{n}.yaml\n" for n in names))
    for n in names[:4]:
        (repo / "runs" / n).mkdir(parents=True)
        (repo / "runs" / n / "metrics.jsonl").write_text('{"step": 7, "kl": 1.0}\n')
    for f in ("final.json", "behaviour.json"):                                  # a: finished, downstream tasks included
        (repo / "runs" / names[0] / f).write_text("{}\n")
    (repo / "runs" / names[2] / "final.json").write_text("{}\n")                # c: trained and scored, its checkpoint there, downstream tasks to come
    (repo / "runs" / names[2] / "checkpoint.pt").write_text("x")
    (repo / "logs" / "queue-gpu0.log").write_text(f"2026-12-09T00:00:00Z start {names[3]}\n2026-12-09T00:01:00Z FAILED {names[3]}\n")   # d: failed
    lines = status()                                                            # no driver: what has begun is stopped
    assert [line.split()[0] for line in lines[:5]] == ["done", "stopped", "stopped", "failed", "waiting"]
    assert '"step": 7' in lines[1] and "downstream tasks" in lines[2] and f"logs/{names[3]}.log" in lines[3]
    assert lines[5] == "SUMMARY 5 runs: 1 done, 0 running, 1 failed, 2 stopped, 1 waiting, 0 set aside" and lines[6].startswith("DRIVER not running")
    (repo / "logs" / "day.alive").write_text("")                                # the driver is alive: the same runs are under way
    lines = status()
    assert [line.split()[0] for line in lines[:5]] == ["done", "running", "running", "failed", "waiting"] and lines[6].startswith("DRIVER alive")
    (repo / "runs" / names[2] / "checkpoint.pt").unlink()                       # trained, and nothing left to score the downstream tasks on
    assert "checkpoint is gone" in status()[2]
    for n in names:
        (repo / "runs" / n).mkdir(parents=True, exist_ok=True)
        for f in ("final.json", "behaviour.json"):
            (repo / "runs" / n / f).write_text("{}\n")
    assert status()[-2] == "SUMMARY 5 runs: all done"
    for n in names[1:]:
        (repo / "runs" / n / "behaviour.json").unlink()
    assert status(LSAE_DOWNSTREAM="0")[-2] == "SUMMARY 5 runs: all done"        # with the downstream tasks left out by the lead author


def test_an_upload_takes_everything_the_lead_author_needs_and_leaves_checkpoints_behind(tmp_path, monkeypatch):
    """What scripts/cluster/save.py selects from a checkout after a day of runs, by the library's own pattern rules:
    every file of every run but its checkpoint, the logs with their history and the notes, the configs; and the
    record it writes first (commit and diff, GPUs, the state of every run)."""
    import importlib.util
    from huggingface_hub.utils import filter_repo_objects
    spec = importlib.util.spec_from_file_location("cluster_save", ROOT / "scripts" / "cluster" / "save.py")
    save = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(save)
    files = ["runs/il8-a-K1-s0/final.json", "runs/il8-a-K1-s0/behaviour.json", "runs/il8-a-K1-s0/metrics.jsonl", "runs/il8-a-K1-s0/metrics.parquet",
             "runs/il8-a-K1-s0/config.yaml", "runs/il8-a-K1-s0/checkpoint.pt", "runs/il14-b-K1-s1/final.json", "runs/il14-b-K1-s1/behaviour.json",
             "runs/il14-b-K1-s1/snapshots/step-000010.pt", "logs/day.log", "logs/queue-gpu0.log", "logs/il8-a-K1-s0.log", "logs/downstream-il8-a-K1-s0.log",
             "logs/history/il8-a-K1-s0.20261209T000000Z.log", "logs/NOTES.md", "logs/skip.txt", "logs/save.log", "logs/check.log", "logs/day.alive",
             "logs/git-state.txt", "logs/machine.txt", "logs/status.txt", "configs/cluster2/il8-a-K1-s0.yaml", ".env", "data/behaviour/mmlu.json",
             "runs-check/il8-a-check-K1-s0/final.json", ".cache/huggingface/x", "results.tgz"]
    sent = set(filter_repo_objects(files, allow_patterns=save.PATTERNS, ignore_patterns=save.IGNORED))
    left = set(files) - sent
    assert left == {"runs/il8-a-K1-s0/checkpoint.pt", "runs/il14-b-K1-s1/snapshots/step-000010.pt", "logs/day.alive", ".env", "data/behaviour/mmlu.json",
                    "runs-check/il8-a-check-K1-s0/final.json", ".cache/huggingface/x", "results.tgz"}
    monkeypatch.chdir(tmp_path)
    save.record()                                                   # outside a checkout and without a GPU it still writes its three files
    assert all((tmp_path / "logs" / name).exists() for name in ("git-state.txt", "machine.txt", "status.txt"))
    assert (tmp_path / "logs" / "git-state.txt").read_text().startswith("commit ")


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


def test_the_last_list_is_the_whole_main_table_in_one_recipe_and_the_instruction_says_how_many():
    """plan.py --final: 4 models x 6 arms x 4 budgets x 3 seeds, then the rate check. Every config is valid and starts
    from nothing; within an arm the models differ only in what a model forces (name, sizes, how 4 contexts an update
    are split, the rate); the committed configs and manifest are the builder's; the README promises the plan's count."""
    import importlib.util
    import json
    import yaml
    from lsae.config import RunConfig
    from lsae.experiments import published as P
    spec = importlib.util.spec_from_file_location("cluster_plan", ROOT / "scripts" / "cluster" / "plan.py")
    plan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(plan)
    names = [c["run"]["name"] for c in plan.final()]
    cells = P.main_table()
    assert len(cells) == 288 and len(names) == 294 and len(set(names)) == 294
    rate = [c["run"]["name"] for c in P.rate_check()]
    assert set(names) - set(rate) == {c["run"] for c in cells} and names[196:202] == rate       # the search before the repeats, apart from the table
    assert all(c["repeats"] is None for c in cells if c["run"] in names[:196]) and all(c["repeats"] for c in cells if c["run"] in names[202:])
    assert plan.owed(ROOT / "no-such-runs") == []                                              # nothing is owed before the check has run
    assert names[:36] == [n for n in names if n.startswith("il14-") and "-ck-" not in n.replace("alone-ck-", "alone-")][:36]
    assert not [n for n in names if "distil" in n or "band-rcorr" in n]

    def flat(x, path=""):
        if isinstance(x, dict):
            for k, v in x.items():
                yield from flat(v, f"{path}.{k}" if path else k)
        else:
            yield path, str(x)

    forced = {"model.name", "run.name", "run.arm", "run.test", "run.seed", "data.order_seed", "data.batch_contexts", "eval.batch_contexts",
              "optim.accumulate", "trainable.calibration_batches", "log.probe.rows", "optim.lr", "trainable.correction_lr",
              "trainable.mask.k", "trainable.mask.initial_active", "eval.matched.target_l0", "objective.terms"}
    resolved = {}
    for c in cells:
        config = RunConfig.model_validate(c["config"])
        assert config.run.init_from is None
        resolved[c["test"], c["arm"], c["neurons_a_layer"], c["seed"]] = dict(flat(config.model_dump()))
        assert yaml.safe_load((ROOT / "configs" / "main-table" / f"{c['run']}.yaml").read_text()) == c["config"]
        r = resolved[c["test"], c["arm"], c["neurons_a_layer"], c["seed"]]
        assert r["data.batch_contexts"] != "8" and int(r["data.batch_contexts"]) * int(r["optim.accumulate"]) == 4       # 4 contexts an update
        assert int(r["trainable.calibration_batches"]) * int(r["data.batch_contexts"]) == (500 if c["arm"] == "band" else 128)
        assert r["model.dtype"] == "bfloat16"
        assert r["optim.max_grad_norm"] == "10.0" and r["optim.train_contexts"] in ("20000", "0")
    for (test, arm, count, seed), r in resolved.items():
        ref = resolved["il8", arm, count, seed]
        assert {k for k in set(r) | set(ref) if r.get(k) != ref.get(k)} <= forced, (test, arm, count, seed)
    manifest = json.loads((ROOT / "configs" / "main-table" / "MANIFEST.json").read_text())
    assert [(m["run"], m["repeats"]) for m in manifest] == [(c["run"], c["repeats"]) for c in cells]
    assert sum(m["repeats"] is not None for m in manifest) == 92 and all(m["path"] == f"runs/{m['run']}" for m in manifest)
    text = (ROOT / "scripts" / "cluster" / "README.md").read_text()
    assert f"**the last list: {len(names)} runs on four\nmodels**" in text and f"SUMMARY {len(names)} runs: all done" in text
    assert f"{len(names)} runs" in (ROOT / "scripts" / "cluster" / "CLAUDE.md").read_text()
    script = (ROOT / "scripts" / "cluster" / "run_day.sh").read_text()
    assert "plan.py --final" in script and "save.py --run" in script
    assert script.index("save.py --run") < script.index('rm -f "runs/$n/checkpoint.pt"')      # sent before it is deleted
    sys.path.insert(0, str(ROOT / "scripts"))
    import load_saved
    assert load_saved.cell("qwen3-0.6b", "lagrangian mask", 64, 42)["run"] == "il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-clip10-K1792-s42"


def test_a_checkpoint_goes_public_only_when_the_private_repository_is_full(tmp_path, monkeypatch):
    """save.py --run: the private repository first; the public one only for a storage-limit refusal, and then only
    the checkpoint with its config and results; any other failure keeps the checkpoint on the machine."""
    import importlib.util
    import sys
    import types
    spec = importlib.util.spec_from_file_location("cluster_save2", ROOT / "scripts" / "cluster" / "save.py")
    save = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(save)
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("HF_TOKEN=x\n")
    run = tmp_path / "runs" / "il8-a-ck-K1-s0"
    run.mkdir(parents=True)
    (run / "final.json").write_text("{}")
    (run / "checkpoint.pt").write_bytes(b"12345")
    calls = []

    def fake_api(refuse: str | None):
        class Api:
            def __init__(self, token=None): pass
            def whoami(self): return {"name": "someone"}
            def create_repo(self, repo, repo_type, private, exist_ok): calls.append(("create", repo, private))
            def upload_folder(self, repo_id, repo_type, folder_path, path_in_repo, allow_patterns, ignore_patterns, commit_message):
                calls.append(("upload", repo_id, allow_patterns))
                if refuse and repo_id.endswith("lsae-cluster"):
                    raise RuntimeError(refuse)
            def list_repo_tree(self, repo, path_in_repo, repo_type):
                return [types.SimpleNamespace(path=f"{path_in_repo}/checkpoint.pt", size=5)]
        return Api

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=fake_api(None)))
    assert save.save_run("il8-a-ck-K1-s0") == "someone/lsae-cluster" and ("create", "someone/lsae-cluster", True) in calls
    assert not [c for c in calls if "lsae-checkpoints" in c[1]]
    calls.clear()
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=fake_api("403 Forbidden: you have exceeded your private storage limit")))
    assert save.save_run("il8-a-ck-K1-s0") == "someone/lsae-checkpoints"
    assert ("create", "someone/lsae-checkpoints", False) in calls and ("upload", "someone/lsae-checkpoints", save.WEIGHTS_ONLY) in calls
    assert not any("log" in pattern for pattern in save.WEIGHTS_ONLY)
    calls.clear()
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=fake_api("ConnectionError: timed out")))
    with pytest.raises(RuntimeError):
        save.save_run("il8-a-ck-K1-s0")
    assert not [c for c in calls if "lsae-checkpoints" in c[1]]                       # the network failing publishes nothing
