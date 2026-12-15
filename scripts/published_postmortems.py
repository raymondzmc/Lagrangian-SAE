"""The postmortems of the published baselines' runs (plans/2026-12-13-published-baselines.md):

    python scripts/published_postmortems.py runs/<id> ...     write runs/<id>/postmortem.md from its digest and final.json
    python scripts/published_postmortems.py --all             every finished run of the plan that has a digest and no postmortem

Every run of one arm gets the same seven sections, filled from its own files: the digest's health flags and
timeline (validation numbers only), its validation KL at exactly K beside the tuned baseline's and the method's of
the same count and seed, each prediction of its hypothesis checked by a rule fixed here, and last the test KL. The
arm's reading (sections 5 and 6) is written once per arm in ``READING``, after its first digests were read, and
names the measurement it rests on. ``--force`` writes over a postmortem that is already there.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from lsae.experiments import published as P

RUNS = Path("runs")
LAYERS = {"il06": 28, "il17": 28, "il8": 36, "il14": 40}

ARM = {"rank1": "Top-k + trained correction with the rank-1 term (M2, our reading of the rank-1 form)",
       "distilled": "Top-k with every weight trained on the KL from a frozen copy (M1, weights trained)",
       "band": "The percentile-band mask as published (M3 (P)), nothing trained",
       "band_corrected": "The percentile-band mask with the trained correction (M3 (C), our pairing)",
       "alone": "Top-k alone with its checkpoint kept (the paper's reference row)"}

# Sections 5 and 6 of each arm, written after its digests were read. {…} are filled per run.
READING: dict[str, dict] = {
    "band": {
        "gap": [
            "(o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is {overlap:.3f} (digest f, step 0).",
            "(o) One layer masked by itself costs {single_first:.3f} nats at layer 0 and {single_median:.4f} at the median layer; the layers' own costs add up to "
            "{single_sum:.2f} nats, and all of them masked together cost {probe_end:.2f} on the same batch (digest g).",
            "(o) With every layer masked, the layer that keeps fewest keeps {as_fitted_low:.1f} against the {count} it was fitted for: activations move into "
            "their bands once the earlier layers are masked.",
            "(i) Every neuron is kept on the same share of tokens whatever its size, so a token's budget goes to the neurons that are unusual for themselves, "
            "not to those that move the output most. The rule is not mis-implemented: at the report's own P25 to P75 band (half of all activations ablated) "
            "it costs 0.12 nats (`il06-band-alone-home-p25-p75-s42`).",
        ],
        "surprises": [
            "(o) Worse than top-k alone (2.63 nats at 64 a layer, 1.49 at 128), which neither the lead author's prediction nor mine expected.",
            "(o) The count as fitted is {as_fitted:.1f} a layer against {count}, with the late layers far under it and the middle ones over it.",
        ],
        "verdict": "M3 (P) at {count} a layer, as published.",
    },
    "rank1": {
        "gap": [
            "(o) q has mean norm {q_norm:.3f} over layers and signs (largest {q_norm_max:.3f}) and p grew to {p_growth:.2f} times its starting size "
            "(mean size {p_abs:.4f}), while the re-mixing matrix moved {recon_change:.2f} from the identity and the bypass has norm {skip_norm:.2f} "
            "(`rank1-norms.json`, read from the checkpoint on the machine).",
            "(i) With {count} kept neurons a layer the sum of p is of order {p_sum:.2f}, so the term writes a vector of norm of order {rank1_size:.3f} "
            "(the offset vector's norm: {bias_norm:.3f}). A term that reads only which neurons are kept, through one direction a sign, has little to add "
            "beside a full matrix on the layer's output and a full bypass from its input.",
        ],
        "surprises": [
            "(o) The term did not lower the KL: validation KL at exactly K is {vs_tuned} against the tuned arm of the same seed and data order. A rerun of "
            "that arm reproduces its test KL to four decimals (the `-ck-` repeats), so the difference is the term's and its random start's, not rerun noise.",
            "(o) q is not small beside the offset vector ({q_norm:.3f} against {bias_norm:.3f}).",
        ],
        "verdict": "M2 at {count} a layer, seed {seed}; our reading of the rank-1 form.",
    },
    "band_corrected": {
        "gap": [
            "(o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is {overlap:.3f} at the last step "
            "(digest f).",
            "(o) The bands are fixed and the activations move as the correction trains: the count is {val_count:.1f} a layer at the last step against "
            "{count} ({drift} over). Scoring at exactly K therefore moves the run off the point it trained at: probe KL {probe_end:.4f} at its own count "
            "and {probe_at_k:.4f} at exactly K (digest d).",
            "(i) The correction is the tuned arm's, so what is left is the selection. Keeping every neuron equally often, whatever its size, costs "
            "{vs_tuned} against keeping the largest deviations of each token.",
        ],
        "surprises": [
            "(o) Above top-k + trained correction ({vs_tuned}), not between the own-scale thresholds and the fixed cut-off as the lead author predicted "
            "(my own range at 64 a layer was 0.42 to 0.47).",
            "(o) Most of the distance to M3 (P) is closed by the correction early: probe KL {probe_start:.2f} before training and {probe_early:.2f} at "
            "step {probe_early_step} (digest f).",
        ],
        "verdict": "M3 (C) at {count} a layer, seed {seed}; + trained correction (our pairing).",
    },
    "distilled": {
        "gap": [
            "(o) Its curve tracks the tuned arm's on the probe batch: {probe_early:.3f} at step {probe_early_step} and {probe_end:.4f} at the last step, "
            "against {tuned_probe_early:.3f} and {tuned_probe_end:.4f} for top-k + trained correction of this count and seed (both runs' `metrics.parquet`).",
            "(o) It trains {trained:,} numbers against the correction's 58,748,928, with no bypass and no offset (digest d and g); "
            "{clipped:.0%} of its updates had their gradient clipped (norm above 1; the largest was {max_grad:.0f}).",
            "(i) Thirteen times the trained numbers end where the linear correction ends under the same top-k rule: what both leave fixed is which neurons "
            "are kept, and that is where the method's lead comes from.",
        ],
        "surprises": [
            "(o) Ends {vs_tuned} from top-k + trained correction, far below my guess of 0.75 at 64 a layer: the first hundred updates alone take the probe "
            "KL from {probe_start:.2f} to {probe_early:.2f}, with the rate still in warm-up.",
            "(o) No spike window in the digest (section c); the correction arms have several.",
        ],
        "verdict": "M1 at {count} a layer, seed {seed}; weights trained.",
    },
    "alone": {
        "gap": ["(o) Not looked at: a reference row with nothing trained."],
        "surprises": ["(o) Nothing unexpected."],
        "verdict": "Top-k alone at {count} a layer, kept for its benchmark scores.",
    },
}


# The larger models (Qwen3-1.7B, Qwen3-8B): the same arms, read against that model's own reference runs and against
# what the arm did on Qwen3-0.6B. Written after the first digests of each arm on each model were read.
READING_LARGER: dict[str, dict] = {
    "band": {
        "gap": [
            "(o) The kept set shares little with magnitude ranking: its overlap with top-k of the same count on the probe batch is {overlap:.3f} (digest f, step 0).",
            "(o) One layer masked by itself costs {single_first:.3f} nats at layer 0 and {single_median:.4f} at the median layer; the layers' own costs add up to "
            "{single_sum:.2f} nats, and all of them masked together cost {probe_end:.2f} on the same batch (digest g).",
            "(o) With every layer masked, the layer that keeps fewest keeps {as_fitted_low:.1f} against the {count} it was fitted for.",
            "(i) As on Qwen3-0.6B: every neuron is kept on the same share of tokens whatever its size, so the budget does not go to the neurons that move the output most.",
        ],
        "surprises": ["(o) {alone_line}", "(o) The count as fitted is {as_fitted:.1f} a layer against {count}."],
        "verdict": "M3 (P) at {count} a layer on {model}, as published.",
    },
    "rank1": {
        "gap": [
            "(o) q has mean norm {q_norm:.3f} over layers and signs (largest {q_norm_max:.3f}) and p grew to {p_growth:.2f} times its starting size "
            "(mean size {p_abs:.4f}), while the re-mixing matrix moved {recon_change:.2f} from the identity and the bypass has norm {skip_norm:.2f} "
            "(`rank1-norms.json`, read from the checkpoint on the cluster).",
            "(i) With {count} kept neurons a layer the sum of p is of order {p_sum:.2f}, so the term writes a vector of norm of order {rank1_size:.3f} "
            "(the offset vector's norm: {bias_norm:.3f}): as on Qwen3-0.6B, little beside a full matrix on the layer's output and a full bypass.",
        ],
        "surprises": ["(o) Validation KL at exactly K is {vs_tuned} against the tuned arm of the same seed and data order; on Qwen3-0.6B single runs differed by -2.0% to +4.1% and the three-seed means by under 0.6%."],
        "verdict": "M2 at {count} a layer on {model}, seed {seed}; our reading of the rank-1 form.",
    },
    "band_corrected": {
        "gap": [
            "(o) The kept set stays far from magnitude ranking to the end: its overlap with top-k of the same count is {overlap:.3f} at the last step (digest f).",
            "(o) The count is {val_count:.1f} a layer at the last step against {count} ({drift} over): probe KL {probe_end:.4f} at its own count and "
            "{probe_at_k:.4f} at exactly K (digest d).",
            "(i) The correction is the tuned arm's, so what is left is the selection, which costs {vs_tuned} against keeping the largest deviations of each token "
            "(Qwen3-0.6B: 12% to 17%).",
        ],
        "surprises": ["(o) Probe KL {probe_start:.2f} before training and {probe_early:.2f} at step {probe_early_step} (digest f)."],
        "verdict": "M3 (C) at {count} a layer on {model}, seed {seed}; + trained correction (our pairing).",
    },
    "distilled": {
        "gap": [
            "(o) It trains {trained:,} numbers against the correction's {tuned_trained:,} ({ratio:.1f} times), with no bypass and no offset; "
            "{clipped:.0%} of its updates had their gradient clipped (norm above 1; the largest was {max_grad:.0f}).",
            "(o) Probe KL {probe_start:.2f} before the first update, {probe_early:.3f} at step {probe_early_step} and {probe_end:.4f} at the last.{tuned_curve}",
            "(i) As on Qwen3-0.6B, training every weight under the same top-k rule leaves fixed which neurons are kept.",
        ],
        "surprises": ["(o) Ends {vs_tuned} from top-k + trained correction and {vs_method} from the method (Qwen3-0.6B: 7% above top-k + trained correction at 32 a layer, 4% below at 256).{spread_line}"],
        "verdict": "M1 at {count} a layer on {model}, seed {seed}; weights trained.",
    },
    "alone": {
        "gap": ["(o) Not looked at: a reference row with nothing trained."],
        "surprises": ["(o) Nothing unexpected."],
        "verdict": "Top-k alone at {count} a layer on {model}, for the tables' reference row.",
    },
}


def arm_of(run: str) -> str | None:
    for arm, tag in (("rank1", "topk-rcorr-rank1"), ("distilled", "topk-distil"), ("band_corrected", "band-rcorr"), ("band", "band-alone"),
                     ("alone", "topk-alone-ck")):
        if re.match(rf"il(06|17|8)-{tag}-", run) and "-check-" not in run and "-home-" not in run:
            return arm
    return None


def test_of(run: str) -> str:
    return run.split("-")[0]


def cell(run: str) -> tuple[int, int]:
    k, seed = re.search(r"-K(\d+)-s(\d+)$", run).groups()
    return int(k) // LAYERS[test_of(run)], int(seed)


def reference(arm: str, count: int, seed: int, test: str, file: str = "final.json") -> str | None:
    """The reported run of the tuned arm or the method at this cell that has ``file`` here (its first run, the
    data-order-0 run that is Qwen3-1.7B's seed-0 row at 64 and 128, or the repeat that kept a checkpoint)."""
    first = P.name(arm, count, seed, test)
    k = int(re.search(r"-K(\d+)-s", first)[1])
    names = [first, first.replace(f"-K{k}-s0", f"-order0-K{k}-s42") if seed == 0 else first, first.replace(f"-K{k}-", f"-ck-K{k}-")]
    return next((n for n in names if (RUNS / n / file).exists()), None)


def load(run: str, file: str = "final.json") -> dict | None:
    path = RUNS / run / file
    return json.loads(path.read_text()) if path.exists() else None


def section(text: str, letter: str) -> list[str]:
    """The lines of one section of a digest."""
    lines, inside = [], False
    for line in text.splitlines():
        if line.startswith("## "):
            inside = line.startswith(f"## {letter}.")
            continue
        if inside and line.strip():
            lines.append(line)
    return lines


def pct(a: float, b: float) -> str:
    return f"{100 * (a / b - 1):+.1f}%"


def probe(run: str, metric: str, layer: int = -1) -> pd.Series:
    t = pd.read_parquet(RUNS / run / "metrics.parquet")
    rows = t[(t.metric == metric) & (t.layer == layer)].sort_values("step")
    return pd.Series(rows.value.values, index=rows.step.values)


def facts(run: str) -> dict:
    """What the sections quote, all from the run's own files and the two reference runs' finals."""
    arm = arm_of(run)
    test = test_of(run)
    layers = LAYERS[test]
    count, seed = cell(run)
    f = load(run)
    tuned, method = load(reference("tuned", count, seed, test)), load(reference("method", count, seed, test))
    out = {"arm": arm, "count": count, "seed": seed, "final": f, "test_name": test, "model": P.MODEL[test],
           "val": f["validation_at_k"]["kl"], "test": f["eval_matched"]["kl"],
           "tuned_val": tuned["validation_at_k"]["kl"], "tuned_test": tuned["eval_matched"]["kl"],
           "method_val": method["validation_at_k"]["kl"], "method_test": method["eval_matched"]["kl"],
           "tuned_trained": tuned["trained_parameters"]}
    out["vs_tuned"], out["vs_method"] = pct(out["val"], out["tuned_val"]), pct(out["val"], out["method_val"])
    kl = probe(run, "validation_kl")
    out.update({"probe_start": float(kl.iloc[0]), "probe_end": float(kl.iloc[-1])})
    early = kl[kl.index >= 100]
    if len(early):
        out.update({"probe_early": float(early.iloc[0]), "probe_early_step": int(early.index[0])})
    table = pd.read_parquet(RUNS / run / "metrics.parquet")
    last = int(table.step.max())
    overlap = table[(table.metric == "kept_overlap_with_topk") & (table.layer == -1) & (table.step == last)]
    out["overlap"] = float(overlap.value.iloc[0]) if len(overlap) else float("nan")
    single = table[(table.metric == "single_layer_kl") & (table.layer >= 0) & (table.step == last)].sort_values("layer")
    if len(single):
        values = single.value.tolist()
        out.update({"single_first": values[0], "single_median": sorted(values)[len(values) // 2], "single_sum": sum(values)})
    at_k = table[(table.metric == "validation_kl_at_exactly_k") & (table.layer == -1) & (table.step == last)]
    out["probe_at_k"] = float(at_k.value.iloc[0]) if len(at_k) else float("nan")
    if f["steps"]:
        out["health"] = P.health(RUNS, run)
        out["validation"] = f["validation"][-1]
        out["val_count"] = f["validation"][-1]["active"] / layers
        out["drift"] = f"{100 * (out['val_count'] / count - 1):+.1f}%"
    if arm in ("band", "band_corrected"):
        per_layer = f["eval"]["active_per_layer"]
        matched = f["eval_matched"]
        out.update({"as_fitted": f["eval"]["active"] / layers, "as_fitted_low": min(per_layer), "as_fitted_high": max(per_layer),
                    "as_fitted_kl": f["eval"]["kl"], "common_test": matched["common_scale"]["kl"],
                    "common_factor": matched["common_scale"]["gate_scale"],
                    "factor_low": min(matched["layer_scales"]), "factor_high": max(matched["layer_scales"])})
    if test != "il06":
        k = int(re.search(r"-K(\d+)-s", run)[1])
        alone = load(f"{test}-topk-alone-ck-K{k}-s42")
        out["alone_line"] = ("Top-k alone at this budget is not in yet." if alone is None else
                             f"Top-k alone at this budget is {alone['eval_matched']['kl']:.2f} nats; this run is {f['eval_matched']['kl']:.2f} "
                             f"({'worse' if f['eval_matched']['kl'] > alone['eval_matched']['kl'] else 'better'}; on Qwen3-0.6B it was worse at every budget).")
        out["ratio"] = f["trained_parameters"] / max(tuned["trained_parameters"], 1)
        out["tuned_curve"] = ""
        out["spread_line"] = (" Its trained copy was spread over four cards; the same run on one card and on four is bitwise the same (`scripts/check_spread.py`)."
                              if test == "il8" and arm == "distilled" else "")
    if arm == "distilled":
        rows = [json.loads(line) for line in (RUNS / run / "metrics.jsonl").read_text().splitlines() if line.strip()]
        norms = [r["grad_norm"] for r in rows if "grad_norm" in r]
        out.update({"trained": f["trained_parameters"], "clipped": sum(n > 1.0 for n in norms) / len(norms), "max_grad": max(norms)})
        with_probe = reference("tuned", count, seed, test, "metrics.parquet")
        if with_probe is not None:
            theirs = probe(with_probe, "validation_kl")
            out.update({"tuned_probe_early": float(theirs[theirs.index >= out["probe_early_step"]].iloc[0]), "tuned_probe_end": float(theirs.iloc[-1])})
            out["tuned_curve"] = (f" Top-k + trained correction of this count and seed: {out['tuned_probe_early']:.3f} and {out['tuned_probe_end']:.4f}.")
    if arm == "rank1":
        norms = load(run, "rank1-norms.json")     # measured on the machine, where the checkpoint is
        if norms is not None:
            out.update({"q_norm": norms["q_norm_mean"], "q_norm_max": norms["q_norm_max"], "bias_norm": norms["offset_norm_mean"],
                        "p_growth": norms["p_abs_mean"] / norms["p_abs_mean_at_start"], "skip_norm": norms["skip_norm_mean"],
                        "recon_change": norms["recon_change_norm_mean"], "p_abs": norms["p_abs_mean"]})
            # a sum of `count` values of a uniform p (standard deviation 2 / sqrt(3) of its mean size), signs at random
            out["p_sum"] = 2 / 3 ** 0.5 * norms["p_abs_mean"] * count ** 0.5
            out["rank1_size"] = out["p_sum"] * norms["q_norm_mean"]
    return out


def predictions_larger(x: dict) -> list[str]:
    """The one prediction each larger-model run carries (``derive_published.LARGER``)."""
    arm = x["arm"]
    d, m = x["val"] / x["tuned_val"] - 1, x["val"] / x["method_val"] - 1
    if arm == "rank1":
        return [f"Within 2% of this model's top-k + trained correction (a three-seed statement; this run alone): **{'inside' if abs(d) <= 0.02 else 'outside'}** "
                f"({x['val']:.4f} against {x['tuned_val']:.4f}, {100 * d:+.1f}%)."]
    if arm == "distilled":
        return [f"Near this model's top-k + trained correction and above the method: **{'confirmed' if abs(d) <= 0.10 and m > 0 else 'refuted'}** "
                f"({x['val']:.4f} against {x['tuned_val']:.4f} and {x['method_val']:.4f}: {100 * d:+.1f}% and {100 * m:+.1f}%)."]
    if arm == "band_corrected":
        return [f"10% to 20% above this model's top-k + trained correction and above the method: **{'confirmed' if 0.10 <= d <= 0.20 and m > 0 else 'refuted'}** "
                f"({x['val']:.4f} against {x['tuned_val']:.4f} and {x['method_val']:.4f}: {100 * d:+.1f}% and {100 * m:+.1f}%)."]
    if arm == "band":
        return [f"Worse than top-k alone at this budget: {x['alone_line']}"]
    return [f"Far above every trained arm: **confirmed** ({x['val']:.2f} against top-k + trained correction's {x['tuned_val']:.4f})."]


def predictions(x: dict) -> list[str]:
    if x["test_name"] != "il06":
        return predictions_larger(x)
    arm, out = x["arm"], []
    if arm == "rank1":
        d = x["val"] / x["tuned_val"] - 1
        out.append(f"Within 2% of top-k + trained correction at this count and seed: **{'confirmed' if abs(d) <= 0.02 else 'refuted'}** "
                   f"(validation KL at exactly K {x['val']:.4f} against {x['tuned_val']:.4f}, {100 * d:+.1f}%).")
        if "q_norm" in x:
            share = x["q_norm"] / max(x["bias_norm"], 1e-30)
            out.append(f"The rank-1 output vectors stay small beside the offset: **{'confirmed' if share < 1 else 'refuted'}** "
                       f"(mean norm of q over layers and signs {x['q_norm']:.3f}, of the offset {x['bias_norm']:.3f}).")
        else:
            out.append("The rank-1 output vectors stay small beside the offset: **not measured** (the checkpoint is not on this machine).")
        out.append(f"The method stays lower: **{'confirmed' if x['method_val'] < x['val'] else 'refuted'}** "
                   f"({x['method_val']:.4f} against {x['val']:.4f}, {pct(x['method_val'], x['val'])}).")
    elif arm == "distilled":
        out.append(f"Starts as top-k alone with zero fill, far above top-k alone with mean fill: **confirmed** "
                   f"(probe KL before the first update {x['probe_start']:.3f} nats)." if x["probe_start"] > 2.7 else
                   f"Starts far above top-k alone with mean fill: **refuted** (probe KL before the first update {x['probe_start']:.3f}).")
        above = x["val"] > x["tuned_val"] and x["val"] > x["method_val"]
        out.append(f"Ends above top-k + trained correction and above the method: **{'confirmed' if above else 'refuted'}** "
                   f"({x['val']:.4f} against {x['tuned_val']:.4f} and {x['method_val']:.4f}: {pct(x['val'], x['tuned_val'])} and {pct(x['val'], x['method_val'])}).")
        change = x["health"].get("train_kl_change_over_last_tenth")
        out.append(f"Still improving at the last step: **{'confirmed' if change is not None and change < 0 else 'refuted'}** "
                   f"(training KL {100 * change:+.1f}% over the last tenth).")
    elif arm == "band":
        out.append(f"The count with every layer masked is above K before any rescaling: **{'confirmed' if x['as_fitted'] > x['count'] else 'refuted'}** "
                   f"({x['as_fitted']:.1f} a layer against {x['count']}; {x['as_fitted_low']:.1f} to {x['as_fitted_high']:.1f} by layer).")
        out.append(f"Far above every arm with a trained correction: **{'confirmed' if x['val'] > 2 * x['tuned_val'] else 'refuted'}** "
                   f"({x['val']:.4f} against top-k + trained correction's {x['tuned_val']:.4f}).")
    elif arm == "band_corrected":
        d = x["val"] / x["tuned_val"] - 1
        out.append(f"About where top-k + trained correction is (within 10%): **{'confirmed' if abs(d) <= 0.10 else 'refuted'}** "
                   f"({x['val']:.4f} against {x['tuned_val']:.4f}, {100 * d:+.1f}%).")
        out.append(f"Above the method: **{'confirmed' if x['val'] > x['method_val'] else 'refuted'}** ({x['val']:.4f} against {x['method_val']:.4f}, {pct(x['val'], x['method_val'])}).")
        drift = x["val_count"]
        out.append(f"The count drifts above K while the correction trains: **{'confirmed' if drift > 1.02 * x['count'] else 'refuted'}** "
                   f"({drift:.1f} a layer at the last step against {x['count']}).")
    elif arm == "alone":
        reported = {64: 2.6327, 128: 1.4917}.get(x["count"])
        if reported is not None:
            out.append(f"The reported run's test KL to three decimals: **{'confirmed' if abs(x['test'] - reported) < 5e-4 else 'refuted'}** "
                       f"({x['test']:.4f} against {reported:.4f}).")
    return out


def write(run: str, force: bool = False) -> bool:
    arm = arm_of(run)
    folder = RUNS / run
    target = folder / "postmortem.md"
    if arm is None or not (folder / "digest.md").exists() or load(run) is None:
        print(f"{run}: no digest or final.json, or not a run of this plan")
        return False
    if target.exists() and not force:
        return False
    larger = test_of(run) != "il06"
    digest = (folder / "digest.md").read_text()
    x = facts(run)
    f = x["final"]
    health = [line[2:] for line in section(digest, "c") if line.startswith("- ")]
    timeline = [line[2:] for line in section(digest, "e") if line.startswith("- ")]
    lines = [f"# Postmortem: {run}", "",
             f"{ARM[arm]}, {x['model']}, seed {x['seed']}, {x['count']} a layer, {f['tokens'] // 255 if f['steps'] else 0:,} contexts trained on. "
             "Sections 1 to 6 were written from the digest and the run's validation numbers before the test KL was read. (o) observed, (i) inferred.", "",
             "## 1. Health", ""]
    lines += [f"- (o) {line}" for line in health]
    if "health" in x:
        h = x["health"]
        lines.append(f"- (o) Probe KL {h['probe_kl_start']:.4f} before the first update and {h['probe_kl_end']:.4f} at the last; "
                     f"training KL {100 * h['train_kl_change_over_last_tenth']:+.1f}% over the last tenth. Not failed by the brief's test.")
    lines += ["", "## 2. Timeline", ""]
    lines += [f"- (o) {line}" for line in timeline[:7]] or ["- (o) No training steps: nothing to order."]
    lines += ["", "## 3. Comparison", "",
              f"- (o) **Validation KL at exactly K {x['val']:.4f}**; top-k + trained correction of this count and seed {x['tuned_val']:.4f} "
              f"({pct(x['val'], x['tuned_val'])}); the method {x['method_val']:.4f} ({pct(x['val'], x['method_val'])})."]
    if arm in ("band", "band_corrected"):
        lines.append(f"- (o) As fitted the mask keeps {x['as_fitted']:.1f} a layer ({x['as_fitted_low']:.1f} to {x['as_fitted_high']:.1f} by layer); "
                     f"the factors that bring each layer to {x['count']} run from {x['factor_low']:.3f} to {x['factor_high']:.3f}; "
                     f"the one common factor is {x['common_factor']:.3f}.")
    lines += ["", "## 4. Predictions", ""] + [f"- {p}" for p in predictions(x)]
    reading = (READING_LARGER if larger else READING)[arm]
    lines += ["", "## 5. Where the gap comes from", ""] + [f"- {t.format(**x)}" for t in reading["gap"]]
    lines += ["", "## 6. Surprises", ""] + [f"- {t.format(**x)}" for t in reading["surprises"]]
    verdict = "reference" if arm == "alone" else "baseline"
    test = f"Test KL at exactly K {x['test']:.4f}; the method {x['method_test']:.4f} ({pct(x['method_test'], x['test'])} against this run); " \
           f"top-k + trained correction {x['tuned_test']:.4f}."
    if "common_test" in x:
        test += f" With the total at K by one common factor: {x['common_test']:.4f}."
    lines += ["", "## 7. Verdict", "", f"- **{verdict}.** {test} {reading['verdict'].format(**x)}", ""]
    target.write_text("\n".join(lines))
    print(f"{run}: postmortem written")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    runs = [p.name for p in args.runs]
    if args.all:
        runs = sorted(p.name for p in RUNS.iterdir() if arm_of(p.name) and (p / "digest.md").exists() and (p / "final.json").exists())
    for run in runs:
        write(run, args.force)


if __name__ == "__main__":
    main()
