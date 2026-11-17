"""Gate 2 of the plan of 2026-11-17: what produces the learned mask's gain. GPT-2 small at 5% and 10% active
(K = 1,848 and 3,684), three seeds, against the learned mask (``M-dual``) as gate 1 scores it.

- ``M-layer``: one learned threshold per layer. Stops the direction if within 15% (learned CATS).
- ``M-dual-perlayer``: one multiplier per layer at K / layers each. Within 15%: the cross-layer budget is not the source.
- ``HC-static``: one static hard-concrete gate per neuron; its rate (0.1 or 0.8) chosen on a pilot; started all open with its count's target ramped to K at 5%, seed 42.
  Stops the direction if within 15% (existing circuit pruning).
- ``M-dual-zero`` against ``topk-uniform-zero``: the gain with dropped neurons at zero, beside the gain at the mean.
- ``M-fixed-x{0.25, 4}`` on seed 42 complete T3's fixed-coefficient sweep (x0.5, x1, x2 exist), at that multiple of the
  coefficient T3's multiplier implies; ``M-fixed-interp`` takes the coefficient interpolated from the five to hit K.

"Within 15%": the learned mask's mean lead over the ablation is under 15% at both budgets.
"""

import math

from lsae.experiments import neurons

KS = (1848, 3684)
WITHIN = 0.15
STOPPERS = ("M-layer", "HC-static")
ABLATIONS = ("M-layer", "M-dual-perlayer", "HC-static", "M-dual-zero")
HC_RATES = (0.1, 0.8)  # Edge Pruning's mask learning rate is 0.8 (source check of 17 Nov); the plan had 0.03 and 0.1
NEW_FACTORS = (0.25, 4.0)
SWEEP = (0.25, 0.5, 1.0, 2.0, 4.0)
G = neurons.GPT2


def implied(t3_final: dict, k: int) -> float:
    """The coefficient per active neuron T3's multiplier implies: its mean over the last 10% of steps, over K."""
    return t3_final["objective"]["active"]["mean_last_10pct"] / k


def configs(t3_finals: dict[str, dict]) -> list[dict]:
    """Gate 2's runs that need no result of this plan (``t3_finals``: T3's finished runs by name)."""
    out = []
    for k in KS:
        for seed in neurons.SEEDS:
            out += [neurons.config(arm, G, k, seed) for arm in ("M-layer", "M-dual-perlayer", "M-dual-zero", "topk-uniform-zero")]
        multiplier = implied(t3_finals[f"t3-M-dual-K{k}-s{neurons.SEEDS[0]}"], k)
        out += [neurons.config(f"M-fixed-x{factor:g}", G, k, neurons.SEEDS[0], coefficient=factor * multiplier) for factor in NEW_FACTORS]
    out += [neurons.config(f"HC-static-{neurons.rate_tag(lr)}", G, KS[0], neurons.SEEDS[0], lr=lr) for lr in HC_RATES]
    return out


def interpolated_coefficient(sweep: list[tuple[float, float]], k: int) -> float | None:
    """The coefficient at which the count would be K, interpolated linearly in log count against log coefficient
    between the two sweep points either side of K; None if the sweep does not bracket K."""
    points = sorted(sweep)
    for (c0, a0), (c1, a1) in zip(points, points[1:]):
        if (a0 - k) * (a1 - k) <= 0 and a0 != a1:
            t = (math.log(k) - math.log(a0)) / (math.log(a1) - math.log(a0))
            return math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0)))
    return None


def sweep_points(finals: list[dict], t3_finals: dict[str, dict], k: int) -> list[tuple[float, float]] | None:
    """(coefficient, count as trained) for the five factors at seed 42; None until all five are in."""
    multiplier = implied(t3_finals[f"t3-M-dual-K{k}-s{neurons.SEEDS[0]}"], k)
    by_name = {f["run"]: f for f in finals}
    points = []
    for factor in SWEEP:
        name = f"ng-M-fixed-x{factor:g}-K{k}-s{neurons.SEEDS[0]}"
        old = f"t3-M-fixed-x{factor:g}-K{k}-s{neurons.SEEDS[0]}"
        f = by_name.get(name) or t3_finals.get(old)
        if f is None:
            return None
        points.append((factor * multiplier, f["eval"]["active"]))
    return points


def derived_configs(finals: list[dict], t3_finals: dict[str, dict]) -> list[dict]:
    out = []
    lr = neurons.chosen_rate(finals, G.test, KS[0], "HC-static", HC_RATES)
    if lr is not None:
        out += [neurons.config("HC-static", G, k, seed, lr=lr) for k in KS for seed in neurons.SEEDS]
    for k in KS:
        points = sweep_points(finals, t3_finals, k)
        coefficient = interpolated_coefficient(points, k) if points else None
        if coefficient is not None:
            out.append(neurons.config("M-fixed-interp", G, k, neurons.SEEDS[0], coefficient=coefficient))
    return out


def within(finals: list[dict], ablation: str, k: int) -> bool | None:
    """Whether the learned mask's mean lead over ``ablation`` at K is under 15%; None until both have every seed."""
    result = neurons.lead(finals, neurons.LEARNED, ablation, G, k)
    return None if result is None else result["mean"] < WITHIN


def reading(finals: list[dict]) -> dict:
    """Each ablation at both budgets, and which of the two that can stop the direction do (within 15% at both)."""
    rows = {ablation: {k: neurons.lead(finals, neurons.LEARNED, ablation, G, k) for k in KS} for ablation in ABLATIONS}
    zero = {k: neurons.lead(finals, "M-dual-zero", "topk-uniform-zero", G, k) for k in KS}
    stops = []
    complete = True
    for ablation in STOPPERS:
        verdicts = [within(finals, ablation, k) for k in KS]
        if None in verdicts:
            complete = False
        elif all(verdicts):
            stops.append(ablation)
    return {"rows": rows, "zero_off": zero, "stops": stops if complete else None}
