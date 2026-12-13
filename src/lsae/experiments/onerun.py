"""The one-run plan of 24 Nov (plans/archive/2026-11-24-one-run.md): the configs of its waves.

Wave 1, step 2 of Part 1, all at Qwen2.5-0.5B 30% (K = 35,016), seed 42:
- rate 0.05 at the normal batch (never skipped: R5);
- the 200-step test: from the rate-0.01 mask, 200 steps at a constant 0.01, 0.03 and 0.1, snapshots at steps 0, 50, 100, 200;
- stay or leave: from the rate-0.01 mask at a constant 0.1, and from the rate-0.1 run's worst snapshot (step 1,500) at a
  constant 0.01, 1,000 steps each with a snapshot every 100.
A run started from a mask starts its multiplier where that mask's run left it, so the count does not jump.

Wave 1, stage A (decision D3): seed-42 pilots at 5% on GPT-2 small and Qwen2.5-0.5B over one correction-rate grid for
top-k with the published correction, the bypass-only arm, the re-mixing-only arm and the joint arm.
"""

from lsae.experiments import neurons
from lsae.experiments.neurons import DRIFT_K, GPT2, JOINT, LEARNED, QWEN, SEEDS, SNAPSHOTS_2, config, rate_tag

GRID = (1e-6, 1e-5, 1e-4, 1e-3)
GOOD = f"starts/{QWEN.test}-{neurons.SLOW}-K{DRIFT_K}-s{SEEDS[0]}"            # the rate-0.01 mask
WORST = f"starts/{QWEN.test}-{LEARNED}-snap-K{DRIFT_K}-s{SEEDS[0]}-step1500"  # the rate-0.1 run's worst snapshot
PILOT_CELLS = ((GPT2, 1848), (QWEN, 5832))


def _named(c: dict, arm: str, k: int) -> dict:
    c["run"].update({"name": f"{c['run']['test']}-{arm}-K{k}-s{c['run']['seed']}", "arm": arm})
    return c


def _from_mask(arm: str, start: str, rate: float, n_steps: int, multiplier: float, snapshots: list[float]) -> dict:
    c = _named(config(LEARNED, QWEN, DRIFT_K, SEEDS[0]), arm, DRIFT_K)
    c["run"]["init_from"] = start
    c["optim"].update({"lr": rate, "schedule": "constant", "train_contexts": n_steps * c["data"]["batch_contexts"]})
    c["objective"]["terms"][0]["controller"]["initial"] = float(multiplier)
    c["trainable"]["mask"]["average_from_step"] = None
    c["log"].update({"snapshot_at": snapshots, "validate_at": [1.0]})
    return c


def step2_configs(good_multiplier: float, worst_multiplier: float) -> list[dict]:
    half = _named(config(LEARNED, QWEN, DRIFT_K, SEEDS[0]), f"{LEARNED}-lr0.05", DRIFT_K)
    half["optim"]["lr"] = 0.05
    half["log"]["snapshot_at"] = list(SNAPSHOTS_2)
    out = [half]
    out += [_from_mask(f"{LEARNED}-c200-{rate_tag(rate)}", GOOD, rate, 200, good_multiplier, [0.0, 0.25, 0.5, 1.0])
            for rate in (0.01, 0.03, 0.1)]
    out.append(_from_mask(f"{LEARNED}-stay", GOOD, 0.1, 1000, good_multiplier, list(SNAPSHOTS_2)))
    out.append(_from_mask(f"{LEARNED}-leave", WORST, 0.01, 1000, worst_multiplier, list(SNAPSHOTS_2)))
    return out


def correction_pilot_configs(have: set[str]) -> list[dict]:
    """Seed 42, each cell's base steps, every rate of ``GRID`` for the four arms; pilots named in ``have`` exist."""
    out = []
    for setting, k in PILOT_CELLS:
        for rate in GRID:
            tag = rate_tag(rate)
            for arm in ("topk-uniform+rcorr", "topk-uniform+corr", "topk-uniform+remix"):
                out.append(config(f"{arm}-{tag}", setting, k, SEEDS[0], lr=rate))
            out.append(_named(config(JOINT, setting, k, SEEDS[0], lr=rate), f"{JOINT}-{tag}", k))
    return [c for c in out if c["run"]["name"] not in have]


def instrumented_config() -> dict:
    """The rate-0.1 run at Qwen2.5-0.5B 30% again, with 21 snapshots and each threshold's path and reversals kept."""
    c = _named(config(LEARNED, QWEN, DRIFT_K, SEEDS[0]), f"{LEARNED}-inst", DRIFT_K)
    c["trainable"]["instrument"] = True
    c["log"]["snapshot_at"] = list(neurons.SNAPSHOTS_0)
    return c


# ----------------------------------------------------------------------------------- stage A, wave 2

import statistics  # noqa: E402

EARLIER_RATE = 1e-4  # the correction rate of every three-seed run before the retune
SEED_CELLS = ((GPT2, 1848, True), (QWEN, 5832, False))   # GPT-2's 5% cell was doubled by the convergence rule
REMIX, BYPASS, CORRECTED = "topk-uniform+remix", "topk-uniform+corr", "topk-uniform+rcorr"
TUNED = "-tuned"


def chosen(finals: list[dict], setting, k: int) -> dict | None:
    """The rate each arm's seed-42 pilots chose at one cell (lowest validation KL at the end); None until all are in."""
    rates = {arm: neurons.chosen_rate(finals, setting.test, k, arm, GRID) for arm in (CORRECTED, BYPASS, REMIX, JOINT)}
    return None if None in rates.values() else rates


def _arm(base: str, rate: float) -> str:
    """The arm name of the three-seed runs at ``rate``: the earlier runs' name if the rate is theirs."""
    return base if rate == EARLIER_RATE else base + TUNED


def stage_a_seed_configs(finals: list[dict]) -> list[dict]:
    """Three seeds at 5% on both models: the re-mixing-only arm at its chosen rate (new), and top-k with the
    correction and the joint arm again where the pilots chose a rate other than the earlier runs'."""
    out = []
    for setting, k, long in SEED_CELLS:
        rates = chosen(finals, setting, k)
        if rates is None:
            return []
        for seed in SEEDS:
            out.append(config(REMIX, setting, k, seed, lr=rates[REMIX], long=long))
            if rates[CORRECTED] != EARLIER_RATE:
                out.append(_named_long(config(CORRECTED, setting, k, seed, lr=rates[CORRECTED], long=long), CORRECTED + TUNED, k))
            if rates[JOINT] != EARLIER_RATE:
                out.append(_named_long(config(JOINT, setting, k, seed, lr=rates[JOINT], long=long), JOINT + TUNED, k))
    return out


def _named_long(c: dict, arm: str, k: int) -> dict:
    return _named(c, arm, k)   # the test prefix already says whether the cell is doubled


def bypass_verdict(finals: list[dict]) -> dict | None:
    """A2's rule: the bypass carries the correction's advantage unless the re-mixing-only arm is at least 15% below
    the learned mask's KL on Qwen2.5-0.5B at 5%, in every seed."""
    remix, mask = neurons._cell(finals, QWEN, REMIX, 5832), neurons._cell(finals, QWEN, LEARNED, 5832)
    if not all(s in remix and s in mask for s in SEEDS):
        return None
    by_seed = [1 - remix[s]["kl"] / mask[s]["kl"] for s in SEEDS]
    return {"by_seed": by_seed, "bypass_carries_it": not all(v >= neurons.JOINT_BEATS for v in by_seed)}


def joint_reread(finals: list[dict]) -> dict | None:
    """The verdict of 19 Nov at 5% on the retuned arms, by its rule: beats if lower KL in every seed and at least 15%
    lower on average; the correction becomes part of the method if the joint arm beats on both models."""
    cells, complete = {}, True
    for setting, k, _ in SEED_CELLS:
        rates = chosen(finals, setting, k)
        if rates is None:
            return None
        arms = (_arm(JOINT, rates[JOINT]), _arm(CORRECTED, rates[CORRECTED]))
        mine, theirs = neurons._cell(finals, setting, arms[0], k), neurons._cell(finals, setting, arms[1], k)
        model = "gpt2" if setting is GPT2 else "qwen"
        if not all(s in mine and s in theirs for s in SEEDS):
            complete = False
            continue
        by_seed = [1 - mine[s]["kl"] / theirs[s]["kl"] for s in SEEDS]
        mean = statistics.fmean(by_seed)
        standing = ("leads" if all(v >= neurons.LEAD for v in by_seed)
                    else "beats" if all(v > 0 for v in by_seed) and mean >= neurons.JOINT_BEATS else "neither")
        cells[(model, k)] = {"arms": arms, "rates": rates, "by_seed": by_seed, "mean": mean, "standing": standing}
    method = None if not complete else all(c["standing"] in ("leads", "beats") for c in cells.values())
    return {"cells": cells, "method": method}


ROLE_MARGIN = 0.05


def role_verdict(reads: dict) -> dict:
    """A3's rule, from role-transfer reads keyed (model, "mask" or "correction", seed): the learned mask is the more
    faithful stand-in if its direction agreement is at least 0.05 above top-k with the correction's, in every seed,
    on both models."""
    gaps = {(model, seed): reads[(model, "mask", seed)]["direction_agreement"] - reads[(model, "correction", seed)]["direction_agreement"]
            for model in ("gpt2", "qwen") for seed in SEEDS}
    return {"gaps": gaps, "mask_more_faithful": all(g >= ROLE_MARGIN for g in gaps.values())}


def fix_pilot_configs() -> list[dict]:
    """Step 3's pilots (R2, applied 24 Nov): seed 42 at Qwen2.5-0.5B 30% and 5%, rate 0.1, one change each:
    the consistency-scaled step, and a per-neuron kernel holding 0.2 of each neuron's calibration tokens."""
    out = []
    for k in (DRIFT_K, 5832):
        scaled = _named(config(LEARNED, QWEN, k, SEEDS[0]), f"{LEARNED}-fixcons", k)
        scaled["optim"]["consistency_scaled"] = True
        kernel = _named(config(LEARNED, QWEN, k, SEEDS[0]), f"{LEARNED}-fixkern", k)
        kernel["trainable"]["mask"]["band_share"] = 0.2
        for c in (scaled, kernel):
            c["log"]["snapshot_at"] = list(SNAPSHOTS_2)
            out.append(c)
    return out
