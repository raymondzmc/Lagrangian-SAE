"""Qwen3-0.6B and Qwen3-1.7B (plans/archive/2026-11-25-qwen3.md): four arms at 1%, 5%, 10% and 30%, each trained arm at the
rate its seed-42 runs choose; the count needed for a fixed KL.

Arms: ``topk-uniform``; the learned mask (``M-dual`` at rate 0.1 or ``M-dual-lr0.01``, whichever seed 42 chooses on
validation KL at K); ``topk-uniform+rcorr-lr<rate>`` (the trained correction at the rate seed 42 chooses);
``M-dual+rcorr-joint`` (thresholds at the mask's kept rate, the correction at its kept rate, trained together).
"""

import math
import statistics

from lsae.experiments import neurons
from lsae.experiments.neurons import JOINT, LEARNED, SEEDS, SLOW, SLOW_RATE, config, rate_tag

SETTINGS = (neurons.QWEN3_06, neurons.QWEN3_17)
MASK_RATES = (neurons.LR, SLOW_RATE)
CORRECTED = neurons.JOINT_COMPETITOR
FIRST_GRID = (1e-5, 1e-4)        # the two rates any earlier cell chose
LEVELS = (1.0, 0.5, 0.2)         # nats: the fixed KLs whose counts are reported


def cells():
    return [(setting, k) for setting in SETTINGS for k in setting.budgets]


def mask_config(setting, k: int, seed: int, rate: float) -> dict:
    if rate == neurons.LR:
        return config(LEARNED, setting, k, seed)
    c = neurons._renamed(config(LEARNED, setting, k, seed), SLOW, k)
    c["optim"]["lr"] = rate
    return c


def corrected_arm(rate: float) -> str:
    return f"{CORRECTED}-{rate_tag(rate)}"


def corrected_config(setting, k: int, seed: int, rate: float) -> dict:
    return config(corrected_arm(rate), setting, k, seed, lr=rate)


def wave1_configs() -> list[dict]:
    """Seed 42: the mask at both rates and the correction at the first two rates; top-k alone, three seeds."""
    out = []
    for setting, k in cells():
        out += [mask_config(setting, k, SEEDS[0], rate) for rate in MASK_RATES]
        out += [corrected_config(setting, k, SEEDS[0], rate) for rate in FIRST_GRID]
        out += [config("topk-uniform", setting, k, seed) for seed in SEEDS]
    return out


def _final(finals: list[dict], name: str) -> dict | None:
    return next((f for f in finals if f["run"] == name), None)


def mask_rate(finals: list[dict], setting, k: int) -> float | None:
    """The rate whose seed-42 run has the lower validation KL at K (``validation_matched``); None until both are in."""
    scores = {}
    for rate in MASK_RATES:
        f = _final(finals, mask_config(setting, k, SEEDS[0], rate)["run"]["name"])
        if f is None or "validation_matched" not in f:
            return None
        scores[rate] = f["validation_matched"]["kl"]
    return min(scores, key=scores.get)


def _corrected_scores(finals: list[dict], setting, k: int) -> dict[float, float]:
    """Validation KL at the end of each seed-42 pilot of the correction that is in, by rate."""
    scores, rate = {}, min(FIRST_GRID) / 100
    while rate <= max(FIRST_GRID) * 100 * 1.01:
        f = _final(finals, corrected_config(setting, k, SEEDS[0], rate)["run"]["name"])
        if f is not None and f.get("validation"):
            scores[rate] = f["validation"][-1]["kl"]
        rate *= 10
    return {float(f"{r:.0e}"): v for r, v in scores.items()}


def corrected_next(finals: list[dict], setting, k: int) -> float | None:
    """The one further rate rule 3 asks for: the next decade beyond the first grid on the side its better rate is
    on. None before both first pilots are in, and once that further pilot is in."""
    scores = _corrected_scores(finals, setting, k)
    if not all(rate in scores for rate in FIRST_GRID):
        return None
    best = min(FIRST_GRID, key=scores.get)
    further = float(f"{best / 10 if best == min(FIRST_GRID) else best * 10:.0e}")
    return None if further in scores else further


def corrected_rate(finals: list[dict], setting, k: int) -> float | None:
    """The correction's kept rate: the lowest validation KL over the first grid and the one further decade; None
    until those three pilots are in."""
    scores = _corrected_scores(finals, setting, k)
    if not all(rate in scores for rate in FIRST_GRID) or corrected_next(finals, setting, k) is not None:
        return None
    return min(scores, key=scores.get)


def wave1b_configs(finals: list[dict]) -> list[dict]:
    """The correction's further decade, where the first two pilots of a cell are in and ask for it."""
    out = []
    for setting, k in cells():
        rate = corrected_next(finals, setting, k)
        if rate is not None:
            out.append(corrected_config(setting, k, SEEDS[0], rate))
    return out


def joint_config(setting, k: int, seed: int, mask: float, correction: float) -> dict:
    c = config(JOINT, setting, k, seed, lr=correction)
    c["optim"]["lr"] = mask
    return c


def wave2_configs(finals: list[dict], joint_seeds=SEEDS) -> list[dict]:
    """For each cell whose rates are chosen: seeds 0 and 1 of the mask and of the correction at their kept rates,
    and the joint arm at both."""
    have = {f["run"] for f in finals}
    out = []
    for setting, k in cells():
        mask, correction = mask_rate(finals, setting, k), corrected_rate(finals, setting, k)
        if mask is not None:
            out += [mask_config(setting, k, seed, mask) for seed in SEEDS[1:]]
        if correction is not None:
            out += [corrected_config(setting, k, seed, correction) for seed in SEEDS[1:]]
        if mask is not None and correction is not None:
            out += [joint_config(setting, k, seed, mask, correction) for seed in joint_seeds]
    return [c for c in out if c["run"]["name"] not in have]


METHODS = ("Top-k alone", "Top-k + trained correction", "Learned mask", "Learned mask + trained correction")


def arms(finals: list[dict], setting, k: int) -> dict[str, str | None]:
    """The arm name each of the four methods has in a cell, at its kept rate (None while a rate is not chosen)."""
    mask, correction = mask_rate(finals, setting, k), corrected_rate(finals, setting, k)
    return {METHODS[0]: "topk-uniform", METHODS[1]: None if correction is None else corrected_arm(correction),
            METHODS[2]: None if mask is None else (LEARNED if mask == neurons.LR else SLOW),
            METHODS[3]: None if mask is None or correction is None else JOINT}


def cell(finals: list[dict], setting, arm: str, k: int) -> dict[int, dict]:
    """The matched test scores of an arm's finished runs in a cell, by seed."""
    out = {}
    for seed in SEEDS:
        f = _final(finals, f"{setting.test}-{arm}-K{k}-s{seed}")
        if f is not None and "eval_matched" in f:
            out[seed] = f["eval_matched"]
    return out


def count_for_kl(points: list[tuple[float, float]], level: float) -> float | str | None:
    """The count at which KL equals ``level``, from (count, KL) points in order of count: interpolated linearly in
    log count against log KL between the first two neighbours that bracket it. "under" if the smallest count is
    already at or below the level, "over" if no count reaches it; None with no points."""
    if not points:
        return None
    if points[0][1] <= level:
        return "under"
    for (k0, v0), (k1, v1) in zip(points, points[1:]):
        if v0 > level >= v1:
            t = (math.log(v0) - math.log(level)) / (math.log(v0) - math.log(v1))
            return math.exp(math.log(k0) + t * (math.log(k1) - math.log(k0)))
    return "over"


def curve(finals: list[dict], setting, method: str) -> list[tuple[float, float]]:
    """(K, mean test KL at a matched count) of a method over the shares where its three seeds are in."""
    points = []
    for k in setting.budgets:
        arm = arms(finals, setting, k)[method]
        scores = cell(finals, setting, arm, k) if arm else {}
        if all(seed in scores for seed in SEEDS):
            points.append((float(k), statistics.fmean(scores[s]["kl"] for s in SEEDS)))
    return points


def timing_configs(n_steps: int = 100, tag: str = "time", settings=SETTINGS) -> list[dict]:
    """Wave 0: ``n_steps`` of each trained arm at 5% on both models, scored on a few validation contexts."""
    out = []
    for setting in settings:
        k = setting.budgets[1]
        contexts = neurons.CONTEXTS_A_STEP[setting.test] * neurons.ACCUMULATE.get(setting.test, 1)
        for c, arm in ((mask_config(setting, k, SEEDS[0], neurons.LR), f"M-{tag}"),
                       (corrected_config(setting, k, SEEDS[0], 1e-4), f"topk-uniform+rcorr-{tag}"),
                       (joint_config(setting, k, SEEDS[0], neurons.LR, 1e-4), f"M-dual+rcorr-joint-{tag}")):
            c["run"].update({"name": f"{setting.test}-{arm}-K{k}-s{SEEDS[0]}", "arm": arm})
            c["optim"]["train_contexts"] = n_steps * contexts
            c["trainable"]["mask"].pop("average_from_step", None)
            c["log"]["validate_at"] = [1.0]
            c["eval"].update({"split": "val", "contexts": setting.pilot_eval_contexts})
            out.append(c)
    return out
