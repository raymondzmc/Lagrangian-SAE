"""Published baselines for the learned neuron mask on Qwen3-0.6B (plans/2026-12-13-published-baselines.md).

Every config here is the tuned top-k + trained correction run of the same count and seed (``tuned``, which the
paper's main table reports) with only what its arm changes:

- ``rank1`` (M2): the correction gains the rank-1 term of Shabalin and Piotrowski's third form, in our reading of it
  (``config.NeuronMaskSection.correction``). Nothing else changes.
- ``distilled`` (M1): the distillation stage of the Goodfire report's fine-tuning. Top-k by ``|a|`` per token and
  layer, dropped neurons at zero, no correction, every weight of the model trained on the KL from a frozen copy.
- ``band`` (M3): the Goodfire report's percentile-band mask, as published (nothing trained) or with the trained
  correction at the tuned arm's settings (our pairing).

Stage E's extra seeds are written only for an arm that came close to the method (``close``).
"""

import json
import math
from pathlib import Path

from lsae.experiments import improve, neurons

TEST = "il06"
COUNTS = (32, 64, 128, 256)
SEEDS = neurons.SEEDS                 # 42, 0, 1
SEED = SEEDS[0]
RATE = 1e-4                           # the tuned arm's, chosen on validation for it
WEIGHT_RATE, FALLBACK_RATE = 1e-5, 3e-6    # M1: the brief's value, and its one fallback if the run diverges
WEIGHT_WARMUP, WEIGHT_CLIP = 200, 1.0
CALIBRATION_CONTEXTS = 500            # M3: the percentiles and the means
CLOSE = 0.25                          # an arm is close if its seed-42 test KL is within this of the method's at 64 or 128

ARMS = {"rank1": "topk-rcorr-rank1-fresh-b1-lr0.0001", "distilled": "topk-distil-fresh-b1-lr1e-05",
        "band": "band-alone", "band_corrected": "band-rcorr-fresh-b1-lr0.0001",
        "tuned": "topk-rcorr-fresh-b1-lr0.0001", "method": "joint-cut-bw0.5-thr0.005-fresh-b1"}


def name(arm: str, count: int, seed: int) -> str:
    return f"{TEST}-{ARMS[arm]}-K{improve.k_for(TEST, count)}-s{seed}"


def tuned(count: int, seed: int) -> dict:
    """The tuned top-k + trained correction run, exactly as reported (``configs/improve-ref`` and its neighbours)."""
    base = improve.baseline(TEST, improve.k_for(TEST, count), seed, RATE)
    return improve.named(improve.fresh(improve.at_level(base, 1)), improve.curve_arm("topk-rcorr", 1, RATE))


def rank1(count: int, seed: int) -> dict:
    c = tuned(count, seed)
    c["trainable"]["correction"] = "recon_skip_rank1"
    return improve.named(c, ARMS["rank1"])


def distilled(count: int, seed: int, rate: float = WEIGHT_RATE) -> dict:
    """Adam at weight decay 0 (which is AdamW's step there), ``rate`` after 200 warm-up updates and then constant,
    gradient norm clipped at 1. The probe keeps no copies of what is trained (0.75 billion numbers here), and no
    snapshots are kept: each would hold the whole model."""
    c = tuned(count, seed)
    k = c["trainable"]["mask"]["k"]
    c["trainable"] = {"kind": "neuron_mask", "calibration_batches": c["trainable"]["calibration_batches"], "off_value": "zero",
                      "mask": {"kind": "topk_layer", "k": k, "score": "absolute"}, "train": "weights"}
    c["optim"].update({"lr": rate, "schedule": "cosine", "warmup_steps": WEIGHT_WARMUP, "min_lr_factor": 1.0,
                       "max_grad_norm": WEIGHT_CLIP, "fused": True})
    c["log"]["probe"]["lean"] = True
    c["log"]["snapshot_at"] = []
    return improve.named(c, improve.curve_arm("topk-distil", 1, rate))


def band(count: int, seed: int, corrected: bool) -> dict:
    """The band mask at this count: every neuron's band from its ``f / 2`` to its ``1 - f / 2`` percentile with
    ``f = count / d_mlp``, on the first 500 contexts of the run's training order; inside its band a neuron takes its
    mean over the same contexts. ``corrected``: with the trained correction, everything else the tuned arm's. Without:
    nothing is trained and the run is scored only (the same pool of contexts, so the same 500 as the corrected run
    of this seed)."""
    c = tuned(count, seed)
    c["trainable"]["mask"] = {"kind": "band", "initial_active": float(improve.k_for(TEST, count))}
    c["trainable"]["calibration_contexts"] = CALIBRATION_CONTEXTS
    c["trainable"]["calibration_batches"] = math.ceil(CALIBRATION_CONTEXTS / c["data"]["batch_contexts"])  # not read
    if corrected:
        return improve.named(c, ARMS["band_corrected"])
    del c["trainable"]["correction"], c["trainable"]["train"]
    c["optim"].update({"train_contexts": 0, "repeat": False})
    c["log"].update({"validate_at": [], "snapshot_at": []})
    return improve.named(c, ARMS["band"])


def alone(count: int, arm: str = "topk-alone-ck") -> dict:
    """The paper's top-k alone row (nothing trained, dropped neurons at their mean; ``improve.reference_configs_e``),
    which was run at 64 and 128 a layer without a checkpoint: here at each budget with its checkpoint kept, so that
    its benchmarks can be scored. With ``arm="topk-alone"`` this is the reported run's config exactly."""
    c = improve.probed(neurons.config("topk-uniform", improve.SETTINGS[TEST], improve.k_for(TEST, count), SEED), TEST, arm)
    c["data"].update({"token_file": improve.FRESH_FILE, "token_sha256": improve.FRESH_SHA256})
    return c


def alone_configs() -> list[dict]:
    return [alone(count) for count in COUNTS]


HOME_BANDS = {"p25-p75": 0.5, "p10-p90": 0.2, "p5-p95": 0.1}     # the Goodfire report's three bands: the share of a layer kept


def band_home(which: str) -> dict:
    """The band mask as published at one of the report's own bands (nothing trained): a check of the
    implementation where the source reports small losses, not a row of any table. Named by its band."""
    c = band(64, SEED, corrected=False)
    setting = improve.SETTINGS[TEST]
    active = HOME_BANDS[which] * setting.n_neurons * setting.n_layers
    c["trainable"]["mask"]["initial_active"] = active
    c["eval"]["matched"]["target_l0"] = active
    arm = f"band-alone-home-{which}"
    c["run"].update({"name": f"{TEST}-{arm}-s{SEED}", "arm": arm})
    return c


def home_configs() -> list[dict]:
    return [band_home(b) for b in HOME_BANDS]


# ------------------------------------------------------------------------------------------- the stages


def stage_a() -> list[dict]:
    """M3 as published at the four budgets (no training)."""
    return [band(count, SEED, corrected=False) for count in COUNTS]


def stage_b() -> list[dict]:
    """M2 on three seeds at the four budgets."""
    return [rank1(count, seed) for count in COUNTS for seed in SEEDS]


def stage_c() -> list[dict]:
    """M1: three seeds at 64 and 128 a layer, seed 42 at 32 and 256."""
    return [distilled(count, seed) for count in (64, 128) for seed in SEEDS] + [distilled(count, SEED) for count in (32, 256)]


def stage_d() -> list[dict]:
    """M3 with the trained correction, seed 42 at the four budgets."""
    return [band(count, SEED, corrected=True) for count in COUNTS]


def stage_e(distilled_close: bool, band_close: bool) -> list[dict]:
    """Only for an arm that came close: M1's seeds 0 and 1 at 32 and 256; M3 with the correction on seeds 0 and 1
    at the four budgets."""
    out = [distilled(count, seed) for count in (32, 256) for seed in SEEDS[1:]] if distilled_close else []
    return out + ([band(count, seed, corrected=True) for count in COUNTS for seed in SEEDS[1:]] if band_close else [])


def checks() -> list[dict]:
    """The full-size check before the stages: 100 steps of each trained arm at 128 a layer with the probe on, and the
    band mask alone, each scored on a few validation contexts."""
    out = [improve.shortened(c) for c in (rank1(128, SEED), distilled(128, SEED), band(128, SEED, corrected=True))]
    alone = improve.shortened(band(128, SEED, corrected=False))
    alone["optim"]["train_contexts"] = 0
    alone["log"].update({"validate_at": [], "snapshot_at": []})
    return out + [alone]


# ------------------------------------------------------------------------------------------- reading the runs


def final(runs: Path, run: str) -> dict | None:
    path = Path(runs) / run / "final.json"
    return json.loads(path.read_text()) if path.exists() else None


def test_kl(f: dict, common: bool = False) -> float:
    """A run's test KL at exactly K. A band mask has two: every layer at K (the brief's rule for it, the default)
    and the total at K by one common scale (``common``), which is how every other threshold arm is scored."""
    matched = f["eval_matched"]
    return matched["common_scale"]["kl"] if common else matched["kl"]


def close(runs: Path, arm: str) -> dict:
    """Whether ``arm`` came close: its seed-42 test KL within 25% of the method's of the same seed at 64 or at 128 a
    layer. For the band mask either of its two scorings counts."""
    out = {"arm": arm, "close": False, "cells": {}, "missing": []}
    for count in (64, 128):
        mine, theirs = final(runs, name(arm, count, SEED)), final(runs, name("method", count, SEED))
        if mine is None or theirs is None:
            out["missing"].append(count)
            continue
        values = [test_kl(mine)] + ([test_kl(mine, common=True)] if "common_scale" in mine["eval_matched"] else [])
        ratio = min(values) / test_kl(theirs) - 1
        out["cells"][count] = {"kl": values, "method": test_kl(theirs), "above_method": ratio}
        out["close"] = out["close"] or ratio <= CLOSE
    # one budget inside the line settles it ("at 64 or at 128"); a "not close" needs both budgets
    if out["missing"] and not out["close"]:
        raise FileNotFoundError(f"{arm} or the method at {out['missing']} a layer on seed {SEED} is not in {runs}")
    return out


def diverged(rows: list[dict], warmup: int = WEIGHT_WARMUP, run: int = 200) -> bool:
    """The brief's test for M1: after warm-up, the training KL stays above its starting value (the first update's)
    for ``run`` consecutive updates. ``rows``: the run's ``metrics.jsonl``, one row an update."""
    rows = sorted((r for r in rows if "kl" in r), key=lambda r: r["step"])
    if not rows:
        return False
    start, above = rows[0]["kl"], 0
    for row in rows:
        above = above + 1 if row["step"] >= warmup and row["kl"] > start else 0
        if above >= run:
            return True
    return False


def health(runs: Path, run: str) -> dict:
    """The brief's health numbers, from a run's own logs: the probe batch's KL before training and at the last
    step (8 held-out contexts, the only validation number every run has at its start), the KL on the 400 validation
    contexts at the end, and the change of the training KL over the last tenth of training (mean of the last
    twentieth of the updates less the mean of the twentieth before it, as a share of the latter)."""
    import pyarrow.parquet as pq

    folder = Path(runs) / run
    table = pq.read_table(folder / "metrics.parquet").to_pandas()
    probe = table[(table.metric == "validation_kl") & (table.layer == -1)].sort_values("step")
    rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
    kl = [r["kl"] for r in sorted((r for r in rows if "kl" in r), key=lambda r: r["step"])]
    out = {"run": run, "probe_kl_start": float(probe.value.iloc[0]), "probe_kl_end": float(probe.value.iloc[-1]),
           "probe_step_end": int(probe.step.iloc[-1])}
    f = final(runs, run)
    if f is not None and f.get("validation"):
        out["validation_kl_end"] = f["validation"][-1]["kl"]
        out["validation_active_end"] = f["validation"][-1]["active"]
    if len(kl) >= 40:
        part = len(kl) // 20
        earlier, later = sum(kl[-2 * part:-part]) / part, sum(kl[-part:]) / part
        out.update({"train_kl_last_tenth_first_half": earlier, "train_kl_last_tenth_second_half": later,
                    "train_kl_change_over_last_tenth": later / earlier - 1})
    out["failed"] = out["probe_kl_end"] > out["probe_kl_start"]
    return out
