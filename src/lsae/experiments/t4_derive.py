"""T4's multiplier arm takes its step from finished runs, so the number is not typed by hand.

The candidates are ``t4.pilot_configs()``: the arm at k = 10, seed 42, full length, one run
per step, scored on the validation split. A candidate qualifies when, over the second half
of its run, its mean total L0 is within 2% of the budget and the standard deviation of the
logged L0 is at most 5% of the budget. Among those the lowest error on the validation split
wins. Nothing is chosen until every candidate has finished, and nothing is chosen if none
qualifies: the plan's rule for that case is that the controller needs work.
"""

import json
import statistics
from pathlib import Path

from lsae.experiments import t4

TOLERANCE = 0.02
OSCILLATION_TOLERANCE = 0.05


def choose_step(runs_dir: str | Path) -> tuple[dict | None, list[str]]:
    runs = Path(runs_dir)
    k, seed = t4.KS[0], t4.SEEDS[0]
    budget = t4.N_LAYERS * k
    quality = {}
    for step in t4.PILOT_STEPS:
        name = f"t4-J-dual-eta{step:g}-k{k}-s{seed}"
        path = runs / name / "final.json"
        if not path.exists():
            return None, []
        final = json.loads(path.read_text())
        rows = [json.loads(line) for line in (runs / name / "metrics.jsonl").read_text().splitlines()]
        tail = [row["l0"] for row in rows if row["step"] >= final["steps"] // 2]
        quality[step] = (abs(statistics.fmean(tail) - budget) / budget, statistics.pstdev(tail) / budget,
                         final["eval"]["fvu"])
    table = "; ".join(f"eta{step:g}: off by {q[0]:.1%}, oscillation {q[1]:.1%}, validation FVU {q[2]:.4f}"
                      for step, q in quality.items())
    steady = {step: q for step, q in quality.items() if q[0] <= TOLERANCE and q[1] <= OSCILLATION_TOLERANCE}
    if not steady:
        return None, [f"T4 multiplier: no candidate held the budget within 2% without oscillating. Candidates: {table}"]
    step = min(steady, key=lambda s: (steady[s][2], s))
    note = (f"T4 multiplier: chose eta{step:g} (lowest validation FVU among the candidates that held the budget "
            f"within 2% without oscillating). Candidates: {table}")
    return {"step_size": step, "proportional_gain": 10 * step}, [note]


def dual_configs(runs_dir: str | Path) -> list[dict]:
    chosen, _ = choose_step(runs_dir)
    if chosen is None:
        return []
    return [t4.config("J-dual", k, seed, **chosen) for k in t4.KS for seed in t4.SEEDS]
