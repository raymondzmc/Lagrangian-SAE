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

# The same baselines on Qwen3-1.7B and Qwen3-8B (14 Dec): each model's own tuned top-k + trained correction run is
# what every arm is built from. Qwen3-1.7B: top-k's rate by count, as chosen on validation there. Qwen3-8B: the
# stable recipe of the cluster's runs (3e-5, gradient norm clipped at 10, the frozen model in half precision).
TESTS = ("il06", "il17", "il8", "il14")
MODEL = {"il06": "Qwen3-0.6B", "il17": "Qwen3-1.7B", "il8": "Qwen3-8B", "il14": "Qwen3-14B"}
LARGE = ("il8", "il14")              # the models of the cluster's stable recipe (Qwen3-14B: 2e-5; added 15 Dec)
NO_WEIGHTS = ("il14",)               # M1 was set aside on 15 Dec, before Qwen3-14B: it has no M1 runs
LARGE_CONTEXTS = 20000               # the contexts the cluster's Qwen3-8B runs read
STUDENT_DEVICES = {"il8": 4}         # M1: the cards the trained copy of the model is spread over (160 GB for Qwen3-8B)


def tuned_rate(test: str, count: int) -> float:
    if test == "il17":
        return improve.RATE17[count]
    return RATE if test == "il06" else improve.LARGE_RATE[test]


def _arm(test: str, count: int, key: str) -> str:
    """An arm's name on a model: the tuned arm's and the method's are the reported runs'; a baseline's is the tuned
    arm's with its own tag in place of ``topk-rcorr``."""
    if test == "il06":
        return ARMS[key]
    rate = tuned_rate(test, count)
    clip = "-clip10" if test in LARGE else ""
    if key == "tuned":
        return improve.curve_arm("topk-rcorr", 1, rate) + clip
    if key == "method":
        if test in LARGE:
            return f"joint-cut-track-bw0.5-thr0.005-fresh-b1-corr{improve.LARGE_RATE[test]:g}-clip10"
        return "joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05"
    if key == "rank1":
        return improve.curve_arm("topk-rcorr-rank1", 1, rate) + clip
    if key == "band_corrected":
        return improve.curve_arm("band-rcorr", 1, rate) + clip
    return {"distilled": ARMS["distilled"], "band": ARMS["band"]}[key]


def name(arm: str, count: int, seed: int, test: str = TEST) -> str:
    return f"{test}-{_arm(test, count, arm)}-K{improve.k_for(test, count)}-s{seed}"


def tuned(count: int, seed: int, test: str = TEST) -> dict:
    """The tuned top-k + trained correction run of a model, exactly as reported (``configs/improve-ref`` and its
    neighbours for Qwen3-0.6B, ``improve.topk17_rest`` and ``edge_seeds`` for Qwen3-1.7B, the cluster's stable
    recipe for Qwen3-8B)."""
    if test == "il06":
        base = improve.baseline(test, improve.k_for(test, count), seed, RATE)
        return improve.named(improve.fresh(improve.at_level(base, 1)), improve.curve_arm("topk-rcorr", 1, RATE))
    if test == "il17":
        rate = improve.RATE17[count]
        return improve.named(improve.fresh(improve.baseline(test, improve.k_for(test, count), seed, rate)), improve.curve_arm("topk-rcorr", 1, rate))
    runs = improve.large_configs(test, LARGE_CONTEXTS, (seed,), (count,), recipe="stable")
    return next(c for c in runs if c["run"]["arm"].startswith("topk-rcorr"))


def rank1(count: int, seed: int, test: str = TEST) -> dict:
    c = tuned(count, seed, test)
    c["trainable"]["correction"] = "recon_skip_rank1"
    return improve.named(c, _arm(test, count, "rank1"))


def distilled(count: int, seed: int, rate: float = WEIGHT_RATE, test: str = TEST) -> dict:
    """Adam at weight decay 0 (which is AdamW's step there), ``rate`` after 200 warm-up updates and then constant,
    gradient norm clipped at 1. The probe keeps no copies of what is trained (0.75 billion numbers here), and no
    snapshots are kept: each would hold the whole model."""
    c = tuned(count, seed, test)
    k = c["trainable"]["mask"]["k"]
    c["trainable"] = {"kind": "neuron_mask", "calibration_batches": c["trainable"]["calibration_batches"], "off_value": "zero",
                      "mask": {"kind": "topk_layer", "k": k, "score": "absolute"}, "train": "weights"}
    if test in STUDENT_DEVICES:
        c["trainable"]["student_devices"] = STUDENT_DEVICES[test]
    if test != "il06":       # one clipping arithmetic on one card and on four (Qwen3-0.6B's runs predate it)
        c["optim"]["clip"] = "placement_free"
    c["optim"].update({"lr": rate, "schedule": "cosine", "warmup_steps": WEIGHT_WARMUP, "min_lr_factor": 1.0,
                       "max_grad_norm": WEIGHT_CLIP, "fused": True})
    c["log"]["probe"]["lean"] = True
    c["log"]["snapshot_at"] = []
    return improve.named(c, improve.curve_arm("topk-distil", 1, rate))


def band(count: int, seed: int, corrected: bool, test: str = TEST) -> dict:
    """The band mask at this count: every neuron's band from its ``f / 2`` to its ``1 - f / 2`` percentile with
    ``f = count / d_mlp``, on the first 500 contexts of the run's training order; inside its band a neuron takes its
    mean over the same contexts. ``corrected``: with the trained correction, everything else the tuned arm's. Without:
    nothing is trained and the run is scored only (the same pool of contexts, so the same 500 as the corrected run
    of this seed)."""
    c = tuned(count, seed, test)
    c["trainable"]["mask"] = {"kind": "band", "initial_active": float(improve.k_for(test, count))}
    c["trainable"]["calibration_contexts"] = CALIBRATION_CONTEXTS
    c["trainable"]["calibration_batches"] = math.ceil(CALIBRATION_CONTEXTS / c["data"]["batch_contexts"])  # not read
    if corrected:
        return improve.named(c, _arm(test, count, "band_corrected"))
    del c["trainable"]["correction"], c["trainable"]["train"]
    c["trainable"].pop("slice_gradients", None)
    c["optim"].update({"train_contexts": 0, "repeat": False})
    c["log"].update({"validate_at": [], "snapshot_at": []})
    return improve.named(c, ARMS["band"])


def rate_check(test: str = "il8", count: int = 64, rates: tuple[float, ...] = (1e-5, 1e-4)) -> list[dict]:
    """Qwen3-8B's one rate (3e-5) was carried from Qwen3-1.7B and never searched there. The three main arms at a
    third and at three times it, seed 42, 64 a layer: whether any arm's reported run is held back by its rate."""
    return [c for rate in rates for c in improve.large_configs(test, LARGE_CONTEXTS, (SEED,), (count,), rate=rate, recipe="stable")]


def alone_on(count: int, test: str, seed: int = SEED) -> dict:
    """Top-k alone on a larger model (nothing trained, dropped neurons at their mean), scored for the tables' row:
    the tuned arm of that model with its correction taken off and no steps."""
    c = tuned(count, seed, test)
    del c["trainable"]["correction"], c["trainable"]["train"]
    c["trainable"].pop("slice_gradients", None)
    c["optim"].update({"train_contexts": 0, "repeat": False})
    c["log"].update({"validate_at": [], "snapshot_at": []})
    return improve.named(c, "topk-alone-ck")


def model_configs(test: str) -> dict[str, list[dict]]:
    """Every run of the published baselines on a larger model, by arm: what Qwen3-0.6B ended with (three seeds of
    M1 and M2 at the four budgets, seed 42 of M3 as published and with the correction), and top-k alone."""
    runs = {"band": [band(c, SEED, False, test) for c in COUNTS],
            "alone": [alone_on(c, test) for c in COUNTS],
            "band_corrected": [band(c, SEED, True, test) for c in COUNTS],
            "rank1": [rank1(c, s, test) for s in SEEDS for c in (64, 128, 32, 256)]}
    if test not in NO_WEIGHTS:
        runs["distilled"] = [distilled(c, s, test=test) for s in SEEDS for c in (64, 128, 32, 256)]
    return runs


def other_seeds(test: str) -> list[dict]:
    """Seeds 0 and 1 of the two arms that train nothing, Top-k Only and Percentile Band (15 Dec): with them every
    arm of the main table has three seeds at four budgets on every model, 72 runs a model. Nothing is trained in
    these, so a seed changes only the 128 calibration contexts (and for Percentile Band the 500 its bands are fitted
    on), which are the first of that seed's training order."""
    out = []
    for seed in SEEDS[1:]:
        for count in COUNTS:
            out.append(alone(count, seed=seed) if test == "il06" else alone_on(count, test, seed))
            out.append(band(count, seed, False, test))
    return out


def spread_check() -> list[dict]:
    """M1 on one card against the same run spread over four (Qwen3-1.7B, 128 a layer, 60 steps): the two must give
    the same training curve, since only where each layer sits differs."""
    out = []
    for devices in (1, 4):
        c = model_checks("il17")[1]
        c["trainable"]["student_devices"] = devices
        c["run"]["name"] = c["run"]["name"].replace("-check-", f"-check-on{devices}-")
        out.append(c)
    return out


def model_checks(test: str) -> list[dict]:
    """The full-size check on a larger model: 60 steps of each trained arm at 128 a layer and the band mask alone,
    scored on a few contexts."""
    out = []
    arms = [rank1(128, SEED, test), distilled(128, SEED, test=test), band(128, SEED, True, test), band(128, SEED, False, test)]
    if test in NO_WEIGHTS:
        del arms[1]
    for c in arms:
        trained = c["optim"]["train_contexts"] > 0
        c = improve.shortened(c, 60)
        if not trained:
            c["optim"]["train_contexts"] = 0
            c["log"].update({"validate_at": [], "snapshot_at": []})
        else:
            c["log"]["snapshot_at"] = []
        c["eval"]["contexts"] = 16
        c["eval"]["matched"]["contexts"] = 16
        c["log"]["probe"]["final_rows"] = [c["log"]["probe"]["final_rows"][0], c["log"]["probe"]["final_rows"][0] + 16]
        out.append(c)
    return out


def alone(count: int, arm: str = "topk-alone-ck", seed: int = SEED) -> dict:
    """The paper's top-k alone row (nothing trained, dropped neurons at their mean; ``improve.reference_configs_e``),
    which was run at 64 and 128 a layer without a checkpoint: here at each budget with its checkpoint kept, so that
    its benchmarks can be scored. With ``arm="topk-alone"`` this is the reported run's config exactly."""
    c = improve.probed(neurons.config("topk-uniform", improve.SETTINGS[TEST], improve.k_for(TEST, count), seed), TEST, arm)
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


COLLAPSE = 1.2      # fixed on 14 Dec, after Qwen3-1.7B's first M1 runs and before the rest finished


def collapsed(rows: list[dict], window: int = 250) -> dict:
    """A run that got worse and stayed worse, which the brief's divergence test misses when the run still ends below
    its starting KL: the training KL's mean over the last ``window`` updates is more than ``COLLAPSE`` times its
    lowest mean over any ``window`` consecutive updates. ``rows``: the run's ``metrics.jsonl``."""
    kl = [r["kl"] for r in sorted((r for r in rows if "kl" in r), key=lambda r: r["step"])]
    if len(kl) < 2 * window:
        return {"collapsed": False}
    sums, total = [], sum(kl[:window])
    sums.append(total)
    for i in range(window, len(kl)):
        total += kl[i] - kl[i - window]
        sums.append(total)
    best = min(range(len(sums)), key=sums.__getitem__)
    last, low = sums[-1] / window, sums[best] / window
    return {"collapsed": last > COLLAPSE * low, "last": last, "best": low, "best_ends_at": best + window, "ratio": last / low}


def fallback(count: int, seed: int, test: str) -> dict:
    """M1's one rerun at the brief's fallback rate, for a run that diverged or collapsed."""
    return distilled(count, seed, FALLBACK_RATE, test)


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


# ----------------------------------------------------------------------------------- the main table in one recipe (15 Dec)
#
# The lead author's decision of 15 Dec: the main table is six arms on three seeds at four budgets on each of the four
# models, every run in ONE recipe, the large models' stable one (4 contexts an update as 2 x 2 or 1 x 4, 20,000
# contexts, 5,000 updates, gradient norm clipped at 10, the frozen model in half precision, Adam's fused step,
# Lagrangian Mask's cut-off following the batch and no averaged thresholds). Only what a model forces differs: its
# name and sizes, how the 4 contexts are split (memory), and each arm's rate, which stays the one chosen on that
# model's validation contexts. Qwen3-0.6B's and Qwen3-1.7B's earlier runs (8 contexts an update on the first, no
# clipping, single precision) stay as the record their ablations and searches were made in.

MAIN_ARMS = ("alone", "tuned", "rank1", "band", "cutoff", "method")
PAPER_NAMES = {"alone": "Top-k Only", "tuned": "Top-k + Correction", "rank1": "Top-k + Rank-1 Correction", "band": "Percentile Band",
               "cutoff": "Tracked Cut-off", "method": "Lagrangian Mask"}
SMALL = ("il06", "il17")
# what the cluster job of 11 Dec and the Alliance runs of 15 Dec reported, without their weights on Hugging Face:
# these cells are run again under a ``-ck`` name (``-ck2`` in place of a ``-ck`` the name has)
REPORTED_LARGE = {"il8": {"tuned": SEEDS, "cutoff": SEEDS, "method": SEEDS, "rank1": SEEDS, "band": (SEED,), "alone": (SEED,)},
                  "il14": {"tuned": SEEDS, "cutoff": SEEDS, "method": SEEDS}}


def _stable(c: dict) -> dict:
    """A Qwen3-0.6B or Qwen3-1.7B config put into the large models' stable recipe (``improve.large_configs``)."""
    trained = c["optim"]["train_contexts"] > 0
    c["data"]["batch_contexts"] = c["eval"]["batch_contexts"] = 2
    c["optim"]["accumulate"] = 2
    if c["trainable"].get("calibration_contexts") is None:
        c["trainable"]["calibration_batches"] = 64                  # 128 contexts, as on every model
    else:                                                           # a band mask: its 500 contexts, in batches of 2 (not read)
        c["trainable"]["calibration_batches"] = math.ceil(c["trainable"]["calibration_contexts"] / 2)
    last = c["data"]["val"][1]
    c["log"]["probe"]["rows"] = [last - 4, last]
    c["log"]["snapshot_at"] = []
    c["model"]["dtype"] = "bfloat16"
    c["optim"]["max_grad_norm"] = improve.LARGE_CLIP
    c["optim"]["fused"] = True
    c["log"]["probe"]["lean"] = True
    if trained:
        c["optim"]["train_contexts"] = LARGE_CONTEXTS
        c["trainable"]["slice_gradients"] = True
    mask = c["trainable"]["mask"]
    arm = c["run"]["arm"]
    if mask.get("kind") == "threshold" and arm.startswith("joint-cut-bw"):
        mask["track_cut"] = improve.TRACK
        arm = arm.replace("joint-cut-bw", "joint-cut-track-bw")
    if mask.get("average_from_step") is not None:
        mask["average_from_step"] = None
    return improve.named(c, f"{arm}-clip{improve.LARGE_CLIP:g}")


def _small(test: str, arm: str, count: int, seed: int) -> dict:
    """An arm of the main table on a small model as it was reported, before the one recipe is applied."""
    if arm == "tuned":
        return tuned(count, seed, test)
    if arm == "rank1":
        return rank1(count, seed, test)
    if arm == "band":
        return band(count, seed, False, test)
    if arm == "alone":
        return alone_on(count, test, seed)       # the tuned arm without its correction, on every model
    if arm == "cutoff":
        rate = (3e-5 if count == 128 else 1e-4) if test == "il06" else improve.RATE17[count]
        return improve.tracked_cutoff(test, count, seed, rate)
    if test == "il06":
        return improve.kept_form(test, count, seed, bandwidth=improve._width())
    return improve.kept_form(test, count, seed, improve.FROZEN_RATE17, bandwidth=improve._width(),
                             arm=f"joint-cut-bw{improve._width():g}-thr0.005-fresh-b1-corr{improve.FROZEN_RATE17:g}")


def _large(test: str, arm: str, count: int, seed: int) -> dict:
    if arm in ("tuned", "cutoff", "method"):
        key = {"tuned": "topk-rcorr", "cutoff": "cutoff-track", "method": "joint-cut-track"}[arm]
        runs = improve.large_configs(test, LARGE_CONTEXTS, (seed,), (count,), recipe="stable")
        return next(c for c in runs if c["run"]["arm"].startswith(key))
    if arm == "rank1":
        return rank1(count, seed, test)
    return band(count, seed, False, test) if arm == "band" else alone_on(count, test, seed)


def main_cell(test: str, arm: str, count: int, seed: int) -> tuple[dict, str | None]:
    """The run of one cell of the main table as the last list makes it, and the reported run it repeats (or None when
    the cell has no reported run in this recipe)."""
    if test in SMALL:
        return _stable(_small(test, arm, count, seed)), None
    c = _large(test, arm, count, seed)
    if seed not in REPORTED_LARGE[test].get(arm, ()):
        return c, None
    first, k = c["run"]["name"], improve.k_for(test, count)
    again = first.replace(f"-ck-K{k}-", f"-ck2-K{k}-") if f"-ck-K{k}-" in first else first.replace(f"-K{k}-", f"-ck-K{k}-")
    c["run"]["name"] = again
    c["run"]["arm"] = again[len(test) + 1:].rsplit(f"-K{k}-", 1)[0]
    return c, first


def main_table() -> list[dict]:
    """Every cell of the main table: 4 models x 6 arms x 4 budgets x 3 seeds = 288, each with its config."""
    out = []
    for test in TESTS:
        for arm in MAIN_ARMS:
            for count in COUNTS:
                for seed in SEEDS:
                    config, first = main_cell(test, arm, count, seed)
                    out.append({"model": MODEL[test], "test": test, "arm": arm, "name": PAPER_NAMES[arm], "neurons_a_layer": count, "seed": seed,
                                "run": config["run"]["name"], "repeats": first, "config": config})
    return out
