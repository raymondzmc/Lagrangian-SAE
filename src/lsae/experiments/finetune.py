"""Stage 3b of the plan of 2026-11-14: does a gate with free per-latent thresholds use a fine-tune against the
model's output better than BatchTopK's single cut does?

Four arms, each a short fine-tune of a finished stage-2 dictionary (32 contexts a step, 37.6M tokens) on 20% more
tokens: 59,200 contexts no run has seen, the same rows in the same order for every arm of a seed.

- ``K0``: BatchTopK continued with its own loss (the reconstruction error only).
- ``KA``: BatchTopK with ``loss = 0.5 * (error + alpha * KL)``, alpha = stopgrad(error / KL).
- ``KB``: the warm-start dictionary (``warm-10+bw-0.03``) under the hybrid gate with its offsets frozen: its
  thresholds keep their ratios and only their common scale moves. The same loss as KA.
- ``KC``: the same with the offsets free.

A fine-tune starts from ``starts/<base run>/checkpoint.pt``: a copy of the base run's checkpoint kept apart from
``runs/``, so that fetching a machine's runs never meets a half-copy of a finished run (``scripts/fleet.py launch``
makes the copy and sends it).

The learning rate is constant and is picked per arm from 1e-5, 5e-5 and 2e-4 by a pilot on seed 0 at k = 64. The
plan does not say by what; fixed here before any pilot ran: the lowest count-matched loss increase on the
validation rows (the pilots are never scored on the test rows). The rate picked at k = 64 is used at k = 16 too.

The rows. ``TOKEN_FILE`` is the screen's token file with 70,000 further contexts appended (new rows of the same
OpenWebText stream, tokenised the same way). Fine-tunes train on the first 59,200 of the new rows; validation and
test rows are the base runs'. The last 8,000 new rows are stage 1's price read and are not trained on.

How it is read, fixed before any run ("Rule for 3b: at matched L0, KC's loss increase is more than 5% below KA's
and KB's in every seed at both budgets"):

- every comparison is on the count-matched scores, same seed;
- the implementation check comes first: KA's loss increase must be more than 5% under K0's in every seed at both
  budgets. If it is not, the stage is not judged until the loss has been checked;
- the dense check: a run of KC with a larger share of latents firing on more than 10% of tokens than KA's run of
  the same seed and budget calls for the rerun with a rank-2 adapter, and the rule then applies to those runs;
- stage 1 recorded a prediction from the spread of the price per latent (90th over 10th percentile): under 3
  predicts a fail, over 10 a pass.
"""

import copy
import re

from lsae.experiments import controller
from lsae.experiments.reading import LOSS_MARGIN_SHARE

ARMS = ("K0", "KA", "KB", "KC")
RATES = (1e-5, 5e-5, 2e-4)
KS = controller.KS
SEEDS = controller.SEEDS
PILOT_K, PILOT_SEED = 64, 0

TOKEN_FILE = "data/tokens/openwebtext-pythia-c128-s42-joined372k.npy"
# scripts/build_tokens.py --join <the screen's file> <its extension>; built 2026-11-15. The extension is
# openwebtext-pythia-c128-s42-ext70k.npy (sha256 1952ed40...), tokenised from rows 303,000 to 373,000 of the GPT-2
# stream (openwebtext-gpt2-s42-ext70k.npy, sha256 2ac76f94...), whose first 303,000 rows were checked to be T1's file.
TOKEN_SHA256 = "054c35a5a325ceb5b0eafc603be423882fee8b5798137fbad213c5dfb0192a3f"
EXTENSION_FILE = "data/tokens/openwebtext-pythia-c128-s42-ext70k.npy"
EXTENSION_SHA256 = "1952ed404692d2a40099778d9bde1a5434338ed0da04239de11167015c17328a"
GPT2_EXTENSION_FILE = "data/tokens/openwebtext-gpt2-s42-ext70k.npy"
GPT2_EXTENSION_SHA256 = "2ac76f94a28158fc1a1be07b5384a443e2e059a50125ed4b9d8aa669846d7d6c"
FRESH = (302000, 361200)  # 20% of the base runs' 296,000 contexts
PRICE_ROWS = (362000, 370000)  # stage 1's price read: about a million tokens that nothing trains on
BASE = {"K0": controller.REFERENCE, "KA": controller.REFERENCE, "KB": controller.WARM, "KC": controller.WARM}


def _base(arm: str, k: int, seed: int) -> dict:
    name = f"c2-{BASE[arm]}-b32-k{k}-s{seed}"
    return next(copy.deepcopy(c) for c in controller.reference_configs() if c["run"]["name"] == name)


def config(arm: str, k: int, seed: int, rate: float, pilot: bool = False) -> dict:
    c = _base(arm, k, seed)
    base_name = c["run"]["name"]
    name = f"ftp-{arm}-lr{rate:g}-k{k}-s{seed}" if pilot else f"ft-{arm}-k{k}-s{seed}"
    c["run"].update({"name": name, "arm": arm, "test": "finetune-pilot" if pilot else "finetune", "init_from": f"starts/{base_name}"})
    c["data"].update({"token_file": TOKEN_FILE, "token_sha256": TOKEN_SHA256, "train": list(FRESH)})
    c["optim"].update({"lr": rate, "schedule": "constant", "warmup_steps": 0, "train_contexts": FRESH[1] - FRESH[0]})
    c["log"]["every_steps"] = 10
    if arm != "K0":
        c["trainable"]["divergence"] = {"kind": "balanced_kl"}
    if arm in ("KB", "KC"):
        base_steps, steps = controller._steps(_base(arm, k, seed)), (FRESH[1] - FRESH[0]) // c["data"]["batch_contexts"]
        c["trainable"]["activation"] = {"kind": "hybrid", "k": k, "bandwidth": 0.03, "initial_threshold": 0.001,
                                        "normalised": {"gain": controller.GAIN}, "free": arm == "KC",
                                        # the common scale ships as its mean over the last 5% of the fine-tune's steps,
                                        # counted from the base run's
                                        "average_from_step": base_steps + controller.average_from(steps)}
        c["objective"]["terms"] = []
    if pilot:
        c["eval"]["split"] = "val"
    return c


def pilot_configs() -> list[dict]:
    return [config(arm, PILOT_K, PILOT_SEED, rate, pilot=True) for arm in ARMS for rate in RATES]


def configs(rates: dict[str, float]) -> list[dict]:
    return [config(arm, k, seed, rates[arm]) for arm in ARMS for k in KS for seed in SEEDS]


# ----------------------------------------------------------------------------------- reading


def chosen_rates(pilots: list[dict]) -> dict[str, float]:
    """Per arm, the pilot rate with the lowest count-matched loss increase; an error unless every pilot is in."""
    found: dict[str, dict[float, float]] = {arm: {} for arm in ARMS}
    for f in pilots:
        match = re.fullmatch(r"ftp-(K[0ABC])-lr([0-9.e-]+)-k\d+-s\d+", f["run"])
        if match:
            found[match[1]][float(match[2])] = f["eval_matched"]["ce_delta"]
    for arm in ARMS:
        if set(found[arm]) != set(RATES):
            raise ValueError(f"arm {arm} has pilots at {sorted(found[arm])}, not at all of {list(RATES)}")
    return {arm: min(found[arm], key=found[arm].get) for arm in ARMS}


def rule(finals: list[dict]) -> dict:
    """The stage's verdict: per (k, seed) how far KC's loss increase is under KA's and KB's, the implementation
    check, and the runs whose dense share calls for the adapter rerun. ``passed`` is None when it is not judged."""
    scored = {(f["arm"], int(re.search(r"-k(\d+)-", f["run"])[1]), f["seed"]): f["eval_matched"] for f in finals}
    keys = [(k, seed) for k in KS for seed in SEEDS]
    if any((arm, k, seed) not in scored for arm in ARMS for k, seed in keys):
        return {"passed": None, "check": "not judged: runs are missing", "cells": {}, "dense": []}
    loss = lambda arm, k, seed: scored[arm, k, seed]["ce_delta"]  # noqa: E731
    checked = all(loss("KA", k, s) < (1 - LOSS_MARGIN_SHARE) * loss("K0", k, s) for k, s in keys)
    cells = {}
    for k, s in keys:
        vs_a, vs_b = loss("KC", k, s) / loss("KA", k, s) - 1, loss("KC", k, s) / loss("KB", k, s) - 1
        cells[k, s] = {"vs_KA": vs_a, "vs_KB": vs_b, "ok": vs_a < -LOSS_MARGIN_SHARE and vs_b < -LOSS_MARGIN_SHARE}
    dense = [(k, s) for k, s in keys if scored["KC", k, s]["dense_frac"] > scored["KA", k, s]["dense_frac"]]
    if not checked:
        behind = [f"k={k} seed {s}" for k, s in keys if not loss("KA", k, s) < (1 - LOSS_MARGIN_SHARE) * loss("K0", k, s)]
        return {"passed": None, "cells": cells, "dense": dense,
                "check": f"FAILED: KA does not beat K0 by more than the margin at {', '.join(behind)}; check the divergence's "
                         "direction, where it is spliced and that alpha is detached before reading the other arms"}
    return {"passed": all(cell["ok"] for cell in cells.values()), "cells": cells, "dense": dense,
            "check": "KA beats K0 by more than the margin in every seed"}


def predicted(p90_over_p10: float) -> str:
    """Stage 1's prediction for this stage from the spread of the price per latent."""
    return "fail" if p90_over_p10 < 3 else "pass" if p90_over_p10 > 10 else "no prediction"

