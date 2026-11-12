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
# The plan gives a margin for explained variance only. For the spliced loss, "matches" is a mean
# absolute paired difference under this share of arm A's own mean loss increase at that budget
# (about what 0.005 of explained variance is worth in nats at both budgets). Fixed on 2026-11-12,
# before arms B, D and E and most of C had finished.
LOSS_MARGIN_SHARE = 0.05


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


def _mean_or_none(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.fmean(values) if values else None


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
            "dead_mean": _mean_or_none([m["eval"].get("dead_frac") for m in members]),
            "dense_mean": _mean_or_none([m["eval"].get("dense_frac") for m in members]),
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


# ------------------------------------------------------------------ from verdicts to the plan's outcome


def decisive(ev: str, loss: str) -> tuple[str, bool]:
    """The verdict that counts and whether the two measures disagreed: the spliced loss decides."""
    return (ev, False) if ev == loss else (loss, True)


def _short(verdict: str) -> str:
    return {"A beats X": "is beaten by A", "X matches A": "matches A", "X beats A": "beats A"}.get(verdict, "is not established")


def t1_outcome(verdicts: dict[str, tuple[str, bool]], cap_share: float | None = None) -> list[str]:
    """The plan's "Then:" rules for one budget (experiments.md, T1), the main one first.

    ``verdicts`` maps an arm (B, C, D, and whichever of A-rho0, A-nocal, C-nocal ran) to its
    decisive verdict against arm A and whether the two measures disagreed. ``cap_share`` is the
    largest share of steps any arm-A run's multiplier spent at its cap.
    """
    core = {arm: verdicts[arm][0] for arm in ("B", "C", "D") if arm in verdicts}
    described = "; ".join(f"{arm} {_short(v)}" for arm, v in core.items())
    behind = {"A beats X"}
    level = {"X matches A", "X beats A"}
    unsettled = [arm for arm, v in core.items() if v.startswith("not established")]
    if len(core) < 3:
        lines = [f"incomplete: {', '.join(arm for arm in ('B', 'C', 'D') if arm not in core)} not finished ({described})"]
    elif unsettled:
        lines = [f"not established: {', '.join(unsettled)} split the seeds; run two more seeds of A and of each ({described})"]
    elif all(v in level for v in core.values()):
        lines = [f"fails: the gain came from calibration or tuning; contribution 2 is dropped and the multiplier is a "
                 f"convenience ({described})"]
    elif all(v in behind for v in core.values()):
        lines = [f"holds: the training path matters; a finding to explain ({described})"]
    elif core["B"] in level and core["C"] in behind and core["D"] in behind:
        lines = [f"weaker: a hinge at the right coefficient is what wins, and the multiplier is the way to find that "
                 f"coefficient in one run; no path effect ({described})"]
    else:
        lines = [f"mixed: no rule of the plan covers this pattern ({described})"]
    if cap_share is not None and cap_share > 0.5:
        lines.append(f"A's multiplier is at its cap for {cap_share:.0%} of steps: the method as published is a hinge "
                     f"penalty at the cap; treat E as the method")
    if verdicts.get("A-rho0", ("", False))[0] == "X matches A":
        lines.append('A and A-rho0 match: "augmented" comes out of the name')
    if core.get("C") in level and verdicts.get("C-nocal", ("", False))[0] == "A beats X":
        lines.append("calibrated C matches A and uncalibrated C does not: the gain is initialisation")
    disagreed = [arm for arm, (_, differed) in verdicts.items() if differed]
    if disagreed:
        lines.append(f"explained variance and the spliced loss disagreed for {', '.join(disagreed)}; the loss decided")
    return lines
