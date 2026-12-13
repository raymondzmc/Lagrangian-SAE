"""The five checks before stage B and stage C (plans/archive/2026-11-25-before-b-and-c.md): their configs and reading rules."""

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
    """Item 3, step 1: the share of the trained correction's gain over mean replacement that a variant keeps."""
    return (read["kl_nothing"] - read[f"kl_{variant}"]) / (read["kl_nothing"] - read["kl_trained"])


ADD_ON_RATE = 1e-4            # the rate the re-mixing-only and joint pilots chose on both 5% cells
SCALE_CELLS = onerun.SEED_CELLS   # GPT-2 small 5% at its doubled length, Qwen2.5-0.5B 5%
WITHIN, CLOSE, LEADS = 1.15, 1.30, 0.85


def _cells(finals: list[dict], arm: str) -> dict:
    return {("gpt2" if setting is GPT2 else "qwen"): neurons._cell(finals, setting, arm, k) for setting, k, _ in SCALE_CELLS}


def scale_more_seeds(finals: list[dict]) -> bool | None:
    """Item 3, step 2: seeds 0 and 1 are trained only if, on seed 42, top-k with offset + scalar is within 30% of the
    re-mixing-only arm on both models. None until seed 42 is in."""
    scale, remix = _cells(finals, neurons.SCALE_TOPK), _cells(finals, onerun.REMIX)
    if not all(SEEDS[0] in scale[m] and SEEDS[0] in remix[m] for m in scale):
        return None
    return all(scale[m][SEEDS[0]]["kl"] <= CLOSE * remix[m][SEEDS[0]]["kl"] for m in scale)


def scale_configs(finals: list[dict]) -> list[dict]:
    """Item 3, step 2: seed 42 of both arms on both cells; then seeds 0 and 1 if ``scale_more_seeds``."""
    have = {f["run"] for f in finals}
    more = scale_more_seeds(finals)
    out = [config(arm, setting, k, seed, lr=ADD_ON_RATE, long=long)
           for seed in (SEEDS if more else SEEDS[:1]) for setting, k, long in SCALE_CELLS for arm in (neurons.SCALE_TOPK, neurons.SCALE_JOINT)]
    return [c for c in out if c["run"]["name"] not in have]


def scale_verdict(finals: list[dict]) -> dict | None:
    """Item 3's two rules, per seed and model: "bias and rescale" (top-k with offset + scalar within 15% of the
    re-mixing-only arm in every seed on both models; no, from seed 42, if the other seeds were not trained), and the
    mask leads (the learned mask with the add-on at least 15% below top-k with it, every seed, both models;
    preliminary on seed 42 alone)."""
    more = scale_more_seeds(finals)
    if more is None:
        return None
    seeds = SEEDS if more else SEEDS[:1]
    scale, joint, remix = _cells(finals, neurons.SCALE_TOPK), _cells(finals, neurons.SCALE_JOINT), _cells(finals, onerun.REMIX)
    if not all(s in cell[m] for cell in (scale, joint, remix) for m in cell for s in seeds):
        return None
    to_remix = {(m, s): scale[m][s]["kl"] / remix[m][s]["kl"] for m in scale for s in seeds}
    to_topk = {(m, s): joint[m][s]["kl"] / scale[m][s]["kl"] for m in scale for s in seeds}
    return {"seeds": list(seeds), "scale_over_remix": to_remix, "mask_over_topk": to_topk,
            "bias_and_rescale": bool(more) and all(v <= WITHIN for v in to_remix.values()),
            "mask_leads": all(v <= LEADS for v in to_topk.values()), "preliminary": not more}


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
