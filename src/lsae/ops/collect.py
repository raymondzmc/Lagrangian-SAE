"""What must be on the laptop before a rented machine is destroyed, and a command runner with a dry mode."""

import subprocess
from pathlib import Path


def missing(runs_dir: str | Path, configs: list[str], failed: list[str] | tuple[str, ...] = (), read_output: str | None = None,
            allow_failed: bool = False, expect: list[str] | tuple[str, ...] = (), root: str | Path = ".",
            checkpoints: bool = True) -> list[str]:
    """One line per thing a machine's runs still lack here: the result, the checkpoint, and the read's output
    when a read was asked for; and each ``expect`` path (relative to ``root``) of a machine that ran one command.
    ``checkpoints=False``: a run's checkpoint is not asked for (a slow host must not hold a finished machine).
    A run that failed on the machine blocks, unless failures are allowed."""
    problems = [f"{path}: not here" for path in expect if not (Path(root) / path).exists()]
    if "script" in failed:
        problems.append("script: failed on the machine")
    for name in configs:
        run = Path(runs_dir) / name
        if name in failed:
            if not allow_failed:
                problems.append(f"{name}: failed on the machine")
            continue
        wanted = ["final.json"] + (["checkpoint.pt"] if checkpoints else []) + ([read_output] if read_output else [])
        for file in wanted:
            if not (run / file).exists():
                problems.append(f"{name}: no {file}")
                break
    return problems


def act(command: list[str], dry: bool, timeout: int | None = None) -> int:
    """Run a command and return its exit status; on a dry run print it and return 0."""
    if dry:
        print("DRY " + " ".join(command), flush=True)
        return 0
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print(f"  timed out after {timeout} s: {' '.join(command)[:200]}", flush=True)
        return 124
    for line in (done.stdout + done.stderr).splitlines()[-6:]:
        print("  " + line[:300], flush=True)
    return done.returncode


# set-up steps whose failure stops the job before any run (smoke-tokens is logged as failed but the job goes on)
SET_UP = ("bootstrap", "unit-tests", "cuda-smoke", "tokens", "qwen-tokens")


def decide(finished: bool, failed: list[str], stage: str | None, lacking: list[str], fetched: bool = True) -> str:
    """What to do with a machine: "wait" while its queue runs, "destroy" when everything it owes is here or when its
    set-up failed (no run ever started, so there is nothing to lose), "keep" when it finished owing something or its
    last fetch failed (what is here may be a partial copy)."""
    if not finished:
        return "destroy" if any(name in SET_UP for name in failed) else "wait"
    return "keep" if lacking or not fetched else "destroy"


STUCK_SECONDS = 30 * 60  # set-up takes about 15 minutes; a machine still in it after 30 has hung (seen 21 Nov: six hours)


def stuck(stage: str | None, launched: float | None, now: float, limit: float = STUCK_SECONDS) -> bool:
    """Whether a machine has hung in set-up: launched more than ``limit`` seconds ago and still at a set-up stage
    (or at none). A machine in its runs is never stuck, however long they take."""
    if launched is None:
        return False
    in_set_up = stage is None or stage in SET_UP or stage == "smoke-tokens"
    return in_set_up and now - launched > limit


def replacement_plan(names: list[str], root: str | Path, minutes: int) -> dict | None:
    """A one-machine plan for a lost queue, from the config files of its runs under ``root``/configs; None if the
    machine had no queue or a config cannot be found (then a person decides)."""
    root = Path(root)
    paths = []
    for name in names:
        found = sorted((root / "configs").glob(f"*/{name}.yaml"))
        if len(found) != 1:
            return None
        paths.append(str(found[0].relative_to(root)))
    return {"minutes": minutes, "queues": [paths]} if paths else None


NEEDED_GB = 20  # a wave's checkpoints and logs come to a few GB; on 24 Nov a full disk ended every collector


def enough_space(free_bytes: int, needed_gb: float = NEEDED_GB) -> bool:
    """Whether the laptop has room to bring a wave's results back."""
    return free_bytes >= needed_gb * 2**30


def keep_trying(look, pause: float, report=print):
    """Run one look of the collector; an error on the laptop's side (a full disk, a file that cannot be written) is
    reported and the look is tried again after ``pause`` seconds, so that the machines are still watched when the
    cause is cleared. Returns what the look returns."""
    import time

    while True:
        try:
            return look()
        except OSError as error:
            report(f"ALERT the collector could not finish a look on the laptop ({error}); trying again")
            time.sleep(pause)
