"""The one-run plan of 24 Nov (plans/2026-11-24-one-run.md): the configs of its waves.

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
