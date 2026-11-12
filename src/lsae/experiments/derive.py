"""T1 configs whose values come from finished runs, so no number is typed by hand.

- Arm B: the hinge held at the mean of arm A's multiplier over its last 10% of steps
  (same k and seed).
- Arm D: the linear penalty at that value divided by k, and at half and twice it.
- Arm E: the proportional gain of the pilot that met the budget within 2% with the
  least oscillation, then fixed for all seeds.

- Arm D again, if those three all end on one side of k: a fourth value on the other side
  (``bracketing``). The plan asks for values that bracket the target, chosen from the first
  results. Its coefficient is read off the line, in log coefficient and log L0, through the
  two finished runs nearest k, aimed 10% past k.

``from_runs`` also returns notes for the report: a multiplier at its cap or at zero is
a finding in itself, and so is a pilot choice.
"""

import json
import math
import statistics
from pathlib import Path

from lsae.experiments import t1

PILOT_TOLERANCE = 0.02


def _final(runs: Path, name: str) -> dict | None:
    path = runs / name / "final.json"
    return json.loads(path.read_text()) if path.exists() else None


def _from_arm_a(runs: Path, k: int, seed: int) -> tuple[list[dict], list[str]]:
    final = _final(runs, f"t1-A-k{k}-s{seed}")
    if final is None:
        return [], []
    stats = final["objective"]["l0"]
    c = stats["mean_last_10pct"]
    tag = f"A k{k}-s{seed}"
    notes = []
    if stats["frac_at_cap"] > 0.5:
        notes.append(f"{tag}: multiplier at its cap for {stats['frac_at_cap']:.0%} of steps; "
                     "the method as published is then a hinge penalty at the cap")
    if stats["frac_at_zero"] > 0.5 or c < 1e-3:
        notes.append(f"{tag}: multiplier at or near zero at the end (last-10% mean {c:.4g}, at zero for "
                     f"{stats['frac_at_zero']:.0%} of steps); the constraint was inactive")
    configs = [t1.config("B", k, seed, coefficient=c)]
    if c > 0:
        scale = {"D-lo": 0.5, "D-mid": 1.0, "D-hi": 2.0}
        configs += [t1.config(arm, k, seed, coefficient=factor * c / k) for arm, factor in scale.items()]
    else:
        notes.append(f"{tag}: no D arms derived, their coefficient would be zero")
    return configs, notes


def _pilot_quality(runs: Path, name: str, k: int) -> tuple[float, float] | None:
    path = runs / name / "metrics.jsonl"
    if not (runs / name / "final.json").exists() or not path.exists():
        return None
    l0 = [json.loads(line)["l0"] for line in path.read_text().splitlines()]
    tail = l0[-max(1, len(l0) // 2):]
    return abs(statistics.fmean(tail) - k) / k, statistics.pstdev(tail) / k


def _from_pilots(runs: Path, k: int) -> tuple[list[dict], list[str]]:
    quality = {arm: _pilot_quality(runs, f"t1-{arm}-k{k}-s{t1.PILOT_SEED}", k) for arm in t1.PILOT_ARMS}
    if any(q is None for q in quality.values()):
        return [], []
    within = {arm: q for arm, q in quality.items() if q[0] <= PILOT_TOLERANCE}
    if within:
        chosen = min(within, key=lambda arm: within[arm][1])
        why = "met the budget within 2% with the least oscillation"
    else:
        chosen = min(quality, key=lambda arm: quality[arm][0])
        why = "no pilot met the budget within 2%; this one came closest"
    gain = float(chosen.removeprefix("E-pilot-kp")) * t1.PAPER_DUAL_STEP * k
    table = "; ".join(f"{arm.removeprefix('E-pilot-')}: off by {q[0]:.1%}, oscillation {q[1]:.1%}"
                      for arm, q in quality.items())
    note = f"E k{k}: chose {chosen.removeprefix('E-pilot-')} ({why}). Pilots: {table}"
    return [t1.config("E", k, seed, proportional_gain=gain) for seed in t1.SEEDS], [note]


def from_runs(runs_dir: str | Path) -> tuple[list[dict], list[str]]:
    runs = Path(runs_dir)
    configs, notes = [], []
    for k in t1.KS:
        for seed in t1.SEEDS:
            more_configs, more_notes = _from_arm_a(runs, k, seed)
            configs += more_configs
            notes += more_notes
        more_configs, more_notes = _from_pilots(runs, k)
        configs += more_configs
        notes += more_notes
    return configs, notes


D_ARMS = ("D-lo", "D-mid", "D-hi")
BRACKET_MARGIN = 1.10


def bracketing(runs_dir: str | Path) -> tuple[list[dict], list[str]]:
    """One more linear-penalty run for each k and seed whose finished D runs all sit on one side of k."""
    runs = Path(runs_dir)
    configs, notes = [], []
    for k in t1.KS:
        for seed in t1.SEEDS:
            points = []
            for arm in D_ARMS:
                final = _final(runs, f"t1-{arm}-k{k}-s{seed}")
                if final is not None:
                    points.append((final["eval"]["l0"], final["objective"]["l0"]["final"]))
            below = all(l0 < k for l0, _ in points)
            if len(points) < 2 or not (below or all(l0 > k for l0, _ in points)):
                continue
            (l0_near, c_near), (l0_far, c_far) = sorted(points, key=lambda p: abs(math.log(p[0] / k)))[:2]
            slope = math.log(l0_far / l0_near) / math.log(c_far / c_near)
            aim = k * BRACKET_MARGIN if below else k / BRACKET_MARGIN
            coefficient = c_near * (aim / l0_near) ** (1 / slope)
            arm = "D-xlo" if below else "D-xhi"
            configs.append(t1.config(arm, k, seed, coefficient=coefficient))
            notes.append(f"D k{k}-s{seed}: every finished run ended {'below' if below else 'above'} the target "
                         f"(nearest: L0 {l0_near:.1f} at {c_near:.4g}); {arm} at {coefficient:.4g} aims at L0 {aim:.1f}")
    return configs, notes
