"""The rules a T1 result is read by, as functions. They follow experiments.md, T1.

- On target: realised L0 within 3% of k.
- A beats X: the paired difference, same seed, favours A in every seed and its mean is
  at least the margin (0.005 in explained variance).
- X matches A: the mean absolute paired difference is under the margin.
- Seeds that disagree on a difference that is not small: not established; two more seeds.
- Swept arms are compared at k by interpolating against log L0 between the runs either side.
"""

import math
import re
import statistics

ON_TARGET_TOLERANCE = 0.03
MARGIN = 0.005


def on_target(l0: float, k: float, tolerance: float = ON_TARGET_TOLERANCE) -> bool:
    return abs(l0 - k) <= tolerance * k


def compare(a: dict, x: dict, higher_is_better: bool = True, margin: float = MARGIN) -> str:
    """Verdict on arm A against arm X from one value per seed for each."""
    if set(a) != set(x):
        raise ValueError(f"paired comparison needs the same seeds: {sorted(a)} against {sorted(x)}")
    sign = 1.0 if higher_is_better else -1.0
    favour_a = [sign * (a[seed] - x[seed]) for seed in sorted(a)]
    if statistics.fmean(abs(d) for d in favour_a) < margin:
        return "X matches A"
    if all(d > 0 for d in favour_a):
        return "A beats X"
    if all(d < 0 for d in favour_a):
        return "X beats A"
    ahead = sum(d > 0 for d in favour_a)
    return f"not established: A is ahead in {ahead} of {len(favour_a)} seeds; run two more seeds of both"


def interpolate_at_target(points: list[tuple[float, float]], k: float) -> float | None:
    """Value at L0 = k, linear in log L0 between the nearest runs below and above; None if not bracketed."""
    points = sorted(points)
    for l0, value in points:
        if l0 == k:
            return value
    below = [p for p in points if p[0] < k]
    above = [p for p in points if p[0] > k]
    if not below or not above:
        return None
    (l0_lo, v_lo), (l0_hi, v_hi) = below[-1], above[0]
    weight = (math.log(k) - math.log(l0_lo)) / (math.log(l0_hi) - math.log(l0_lo))
    return v_lo + weight * (v_hi - v_lo)


def run_key(final: dict) -> tuple[str, int, int]:
    """(arm, k, seed) from a run named ``<test>-<arm>-k<k>-s<seed>``."""
    match = re.fullmatch(r".+?-(?P<arm>.+)-k(?P<k>\d+)-s(?P<seed>\d+)", final["run"])
    if match is None:
        raise ValueError(f"cannot read arm, k and seed from run name {final['run']!r}")
    return match["arm"], int(match["k"]), int(match["seed"])


def _mean_sd(values: list[float]) -> tuple[float, float | None]:
    return statistics.fmean(values), (statistics.stdev(values) if len(values) > 1 else None)


def summarise(finals: list[dict]) -> list[dict]:
    """One row per arm and budget: mean and spread across seeds, at realised L0."""
    groups: dict = {}
    for final in finals:
        arm, k, _ = run_key(final)
        groups.setdefault((arm, k), []).append(final)
    rows = []
    for (arm, k), members in sorted(groups.items()):
        l0 = [m["eval"]["l0"] for m in members]
        ev_mean, ev_sd = _mean_sd([m["eval"]["explained_variance"] for m in members])
        ce_mean, ce_sd = _mean_sd([m["eval"]["ce_delta"] for m in members])
        multipliers = [m["objective"]["l0"] for m in members if "l0" in m["objective"]]
        rows.append({
            "arm": arm, "k": k, "seeds": len(members),
            "l0_mean": statistics.fmean(l0), "l0_sd": _mean_sd(l0)[1],
            "on_target": sum(on_target(v, k) for v in l0),
            "ev_mean": ev_mean, "ev_sd": ev_sd, "ce_delta_mean": ce_mean, "ce_delta_sd": ce_sd,
            "coef_final_mean": statistics.fmean(m["final"] for m in multipliers) if multipliers else None,
            "frac_at_cap_max": max((m["frac_at_cap"] for m in multipliers), default=None),
            "frac_at_zero_max": max((m["frac_at_zero"] for m in multipliers), default=None),
        })
    return rows


def family_value(members: list[dict], k: float, metric: str) -> tuple[float, str]:
    """A swept arm's entry at budget k for one seed: interpolated, or its closest run if k is not bracketed."""
    points = [(m["eval"]["l0"], m["eval"][metric]) for m in members]
    value = interpolate_at_target(points, k)
    if value is not None:
        return value, "interpolated"
    l0, value = min(points, key=lambda p: abs(math.log(p[0]) - math.log(k)))
    return value, f"closest run (L0 {l0:.1f}); target not bracketed"


def at_fractions(rows: list[dict], key: str, fractions: list[float]) -> list[float | None]:
    """A logged quantity at shares of the way through training: the logged step nearest each share."""
    last = rows[-1]["step"]
    return [min(rows, key=lambda row: abs(row["step"] - fraction * last)).get(key) for fraction in fractions]
