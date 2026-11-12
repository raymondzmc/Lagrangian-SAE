"""GPU-hours of a test, projected from short timing runs (``configs/timing``).

A timing run is a real config cut short, so set-up and evaluation take what they take
in a full run and only the number of steps differs:

    full run = (wall-clock time - training time of the timing run) + steps * seconds per step

Seconds per step are read from the timing run's log. A latent first counts as dead
after ``dead_tokens`` tokens, and from then on the auxiliary loss adds work. A timing
run long enough to get there is costed at its rate after that point; a shorter one
borrows the extra cost per step from the runs that did get there.
"""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import yaml

from lsae.config import RunConfig
from lsae.experiments import t1

WARMUP_STEPS = 100  # a process's first steps are slower (memory allocation, kernel selection)


@dataclass(frozen=True)
class Timing:
    kind: str
    steps: int
    wall_seconds: float
    train_seconds: float
    early: float         # seconds per step before any latent can count as dead
    late: float | None   # and after; None when the run stops before that point

    @property
    def fixed_seconds(self) -> float:
        """Loading the model, fitting scales, calibrating and evaluating."""
        return self.wall_seconds - self.train_seconds


@dataclass(frozen=True)
class PlannedRun:
    name: str
    arm: str
    steps: int


def _rate(rows: list[dict]) -> float | None:
    if len(rows) < 2:
        return None
    return (rows[-1]["seconds"] - rows[0]["seconds"]) / (rows[-1]["step"] - rows[0]["step"])


def read_timing(run_dir: str | Path, wall_seconds: float) -> Timing:
    run_dir = Path(run_dir)
    final = json.loads((run_dir / "final.json").read_text())
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    dead_tokens = config["trainable"]["aux"]["dead_tokens"]
    early = _rate([r for r in rows if r["step"] >= WARMUP_STEPS and r["tokens"] < dead_tokens])
    late = _rate([r for r in rows if r["tokens"] >= dead_tokens])
    if early is None:
        raise ValueError(f"{run_dir} is too short to time: it needs logged steps after step {WARMUP_STEPS}")
    return Timing(kind=final["arm"], steps=final["steps"], wall_seconds=wall_seconds,
                  train_seconds=final["train_seconds"], early=early, late=late)


def aux_extra(timings) -> float:
    """Extra seconds per step once latents can be dead: the largest slowdown any timing run saw."""
    slowdowns = [t.late - t.early for t in timings if t.late is not None]
    return max([0.0, *slowdowns])


def run_seconds(timing: Timing, steps: int, aux_extra: float) -> float:
    per_step = timing.late if timing.late is not None else timing.early + aux_extra
    return timing.fixed_seconds + steps * per_step


def kind_of(arm: str) -> str:
    """The timing run whose training step costs what this arm's does."""
    site = "tc-" if arm.startswith("tc-") else ""
    inner = re.sub(r"-l\d+$", "", arm.removeprefix("tc-"))  # T2 runs an arm at other layers
    if inner in ("TopK", "BatchTopK"):
        return site + inner
    if inner.startswith("C-") and not site:
        return "C-x1"
    return site + "A"  # every other arm is arm A's step with another penalty or coefficient rule


def t1_plan() -> list[PlannedRun]:
    """Every run of T1, including those whose coefficient is not known yet (it does not change the cost)."""
    configs = t1.static_configs()
    for arm in t1.DEPENDENT_ARMS:
        value = {"proportional_gain": 1.0} if arm == "E" else {"coefficient": 1.0}
        configs += [t1.config(arm, k, seed, **value) for k in t1.KS for seed in t1.SEEDS]
    return [PlannedRun(c["run"]["name"], c["run"]["arm"], RunConfig.model_validate(c).n_steps) for c in configs]


def wall_seconds(queue_log: str) -> dict[str, float]:
    """Wall-clock seconds of each run that finished, from the lines ``scripts/remote/queue.sh`` prints."""
    started, out = {}, {}
    for line in queue_log.splitlines():
        parts = line.split()
        if len(parts) != 3:
            continue
        stamp, event, name = parts
        when = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ")
        if event == "start":
            started[name] = when
        elif event == "done" and name in started:
            out[name] = (when - started[name]).total_seconds()
    return out


def estimate(timings, plan: list[PlannedRun]) -> tuple[list[dict], float]:
    """One row per arm (runs, steps, hours each, hours) and the total GPU-hours of the plan."""
    timings = list(timings)
    by_kind = {t.kind: t for t in timings}
    extra = aux_extra(timings)
    groups: dict = {}
    for run in plan:
        groups.setdefault((run.arm, run.steps), []).append(run)
    rows = []
    for (arm, steps), members in groups.items():
        kind = kind_of(arm)
        if kind not in by_kind:
            raise KeyError(f"arm {arm} needs the timing run of kind {kind}, which is missing")
        hours = run_seconds(by_kind[kind], steps, extra) / 3600
        rows.append({"arm": arm, "kind": kind, "runs": len(members), "steps": steps,
                     "hours_each": hours, "hours": hours * len(members)})
    return rows, sum(row["hours"] for row in rows)
