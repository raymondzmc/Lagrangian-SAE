"""What must be on the laptop before a rented machine is destroyed, and a command runner with a dry mode."""

import subprocess
from pathlib import Path


def missing(runs_dir: str | Path, configs: list[str], failed: list[str] | tuple[str, ...] = (), read_output: str | None = None,
            allow_failed: bool = False, expect: list[str] | tuple[str, ...] = (), root: str | Path = ".") -> list[str]:
    """One line per thing a machine's runs still lack here: the result, the checkpoint, and the read's output
    when a read was asked for; and each ``expect`` path (relative to ``root``) of a machine that ran one command.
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
        wanted = ["final.json", "checkpoint.pt"] + ([read_output] if read_output else [])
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
