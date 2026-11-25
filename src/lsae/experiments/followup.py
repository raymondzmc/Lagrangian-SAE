"""The five checks before stage B and stage C (plans/2026-11-25-before-b-and-c.md): their configs and reading rules."""

import statistics

from lsae.experiments import neurons, onerun
from lsae.experiments.neurons import DRIFT_K, GPT2, LEARNED, QWEN, SEEDS, SLOW, config, rate_tag

CORRECTED = onerun.CORRECTED
GRID = onerun.GRID
EXTRA = 1e-7          # piloted only if the grid's lowest rate is chosen
BEATS = neurons.JOINT_BEATS


def _arm(rate: float) -> str:
    return f"{CORRECTED}-{rate_tag(rate)}"


def item1_rate(finals: list[dict]) -> float | None:
    """The correction's rate at Qwen2.5-0.5B 30%: the lowest validation KL at the end on seed 42 over the grid, and
    over the grid with 1e-7 if the grid's lowest rate was chosen. None while a pilot it needs is missing."""
    rate = neurons.chosen_rate(finals, QWEN.test, DRIFT_K, CORRECTED, GRID)
    if rate is None or rate != min(GRID):
        return rate
    return neurons.chosen_rate(finals, QWEN.test, DRIFT_K, CORRECTED, (EXTRA,) + GRID)


def item1_configs(finals: list[dict]) -> list[dict]:
    """What item 1 still has to train: the missing pilots of the grid; then 1e-7 if the grid's lowest was chosen; then
    seeds 0 and 1 at the chosen rate (seed 42 is the pilot at that rate)."""
    have = {f["run"] for f in finals}

    def missing(rate: float, seeds) -> list[dict]:
        return [c for c in (config(_arm(rate), QWEN, DRIFT_K, seed, lr=rate) for seed in seeds) if c["run"]["name"] not in have]

    pilots = [c for rate in GRID for c in missing(rate, SEEDS[:1])]
    if pilots:
        return pilots
    if neurons.chosen_rate(finals, QWEN.test, DRIFT_K, CORRECTED, GRID) == min(GRID):
        extra = missing(EXTRA, SEEDS[:1])
        if extra:
            return extra
    return missing(item1_rate(finals), SEEDS[1:])


def beats(mine: list[float], theirs: list[float]) -> bool:
    """The rule of 19 Nov: lower KL in every seed and at least 15% lower on the mean."""
    return all(a < b for a, b in zip(mine, theirs)) and statistics.fmean(mine) <= (1 - BEATS) * statistics.fmean(theirs)


def item1_verdict(finals: list[dict]) -> dict | None:
    rate = item1_rate(finals)
    if rate is None:
        return None
    mask, corrected = neurons._cell(finals, QWEN, SLOW, DRIFT_K), neurons._cell(finals, QWEN, _arm(rate), DRIFT_K)
    if not all(s in mask and s in corrected for s in SEEDS):
        return None
    m, c = [mask[s]["kl"] for s in SEEDS], [corrected[s]["kl"] for s in SEEDS]
    standing = "the correction beats the mask" if beats(c, m) else "the mask beats the correction" if beats(m, c) else "neither"
    return {"rate": rate, "mask": m, "correction": c, "correction_below_mask": 1 - statistics.fmean(c) / statistics.fmean(m),
            "standing": standing}


def healthy_instrumented_configs() -> list[dict]:
    """Item 5a: the instrumented run in the two healthy cells, at their own settings (rate 0.1), seed 42."""
    out = []
    for setting, k in ((QWEN, 5832), (GPT2, 11064)):
        c = onerun._named(config(LEARNED, setting, k, SEEDS[0]), f"{LEARNED}-inst", k)
        c["trainable"]["instrument"] = True
        c["log"]["snapshot_at"] = list(neurons.SNAPSHOTS_0)
        out.append(c)
    return out


ROLE_MARGIN = onerun.ROLE_MARGIN


def role_verdict(mask: list[float], correction: list[float]) -> str:
    """Item 2: more faithful by at least 0.05 of direction agreement in every seed, either way; otherwise neither."""
    gaps = [a - b for a, b in zip(mask, correction)]
    if all(g >= ROLE_MARGIN for g in gaps):
        return "the mask is the more faithful stand-in"
    if all(g <= -ROLE_MARGIN for g in gaps):
        return "the correction is the more faithful stand-in"
    return "neither"


def recovered(read: dict, variant: str) -> float:
    """Item 3: the share of the trained correction's gain over the mask alone that a variant keeps."""
    return (read["kl_nothing"] - read[f"kl_{variant}"]) / (read["kl_nothing"] - read["kl_trained"])


def remix_verdict(reads: list[dict]) -> str:
    """Item 3's rule over the re-mixing-only arm's reads (every seed, both models)."""
    shares = [recovered(r, "scalar") for r in reads]
    if all(s >= 0.8 for s in shares):
        return "a rescaling and a shift"
    if all(s < 0.5 for s in shares):
        return "a change of directions"
    return "mixed"


SMALL_SHARES, LEVEL = (0.02, 0.05, 0.10), 0.02


def circuit_verdict(rows: list[dict]) -> dict:
    """Item 4: per small share, whether the task-trained mask is above both per-prompt baselines by more than 0.02."""
    out = {}
    for share in SMALL_SHARES:
        at = {r["arm"]: r["faithfulness"] for r in rows if abs(r["share"] - share) < 1e-9}
        best = max(at["prompt-neurons"], at["prompt-pairs"])
        out[share] = {"task_trained": at["task-trained"], "best_baseline": best, "stands": at["task-trained"] - best > LEVEL}
    return out


FAILING = {"reversal": (0.129, 0.137), "net_over_path": (0.16, 0.23), "half_batch": (0.50, 0.51)}


def noise_verdict(cells: dict[str, list[dict]]) -> dict:
    """Item 5a: which measurements put both healthy cells outside the failing cell's range, in every window after the
    first (reversal under 0.11, net over path above 0.30) or at all three points (half-batch agreement above 0.55)."""
    later = [w for windows in cells.values() for w in windows[1:]]
    halves = [w["half_batch_sign_agreement"] for windows in cells.values() for w in windows if "half_batch_sign_agreement" in w]
    return {"reversal": all(w["median_reversal_rate"] < 0.11 for w in later),
            "net_over_path": all(w["median_net_over_path"] > 0.30 for w in later),
            "half_batch": bool(halves) and all(h > 0.55 for h in halves)}
