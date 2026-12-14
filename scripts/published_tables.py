"""Tables of the published baselines on Qwen3-0.6B (plans/2026-12-13-published-baselines.md), from ``runs/``:

    python scripts/published_tables.py            every table, as markdown
    python scripts/published_tables.py main|against|bands|health|references|close     one of them

A cell says "not run" or "not scored" where a run or its benchmark scoring is not on this machine. Test KL, loss
increase and top-1 agreement are a run's matched scoring (``eval_matched`` in its ``final.json``: 2,000 test contexts
at exactly K); the benchmarks are its ``behaviour.json``. The reported runs of top-k + trained correction and of
the method kept no checkpoint; where one was trained again to keep it (``-ck-``), its benchmark scores are used.
"""

import argparse
import json
import statistics
from pathlib import Path

from lsae.experiments import published as P

RUNS = Path("runs")
COUNTS = {32: 896, 64: 1792, 128: 3584, 256: 7168}
NOISE_ONE, NOISE_THREE = 0.014, 0.029
BEATS = 0.15

# key, the row's label, the note the brief asks for on every row
ROWS = (("alone", "Top-k alone", "nothing trained"),
        ("tuned", "Top-k + trained correction", "re-mixing + bypass; tuned"),
        ("rank1", "M2: top-k + trained correction with the rank-1 term", "our reading of the rank-1 form"),
        ("band", "M3 (P): percentile-band mask", "as published"),
        ("band_corrected", "M3 (C): percentile-band mask", "+ trained correction (our pairing)"),
        ("distilled", "M1: top-k + KL distillation of the weights", "weights trained"),
        ("method", "The method", ""))
BENCHMARKS = (("arc_easy", "ARC-Easy"), ("hellaswag", "HellaSwag"), ("mmlu", "MMLU"))
TASKS = (("ioi", "IOI"), ("mcqa", "MCQA"))


def names(arm: str, count: int, seed: int) -> list[str]:
    """The run of ``arm`` at this count and seed, then the repeats of it that kept a checkpoint."""
    k = COUNTS[count]
    if arm == "alone":
        return [f"il06-topk-alone-K{k}-s{seed}", f"il06-topk-alone-ck-K{k}-s{seed}"]
    if arm in ("tuned", "method"):
        first = P.name(arm, count, seed)
        return [first, first.replace(f"-K{k}-", f"-ck-K{k}-")]
    return [P.name(arm, count, seed)]


def load(run: str, file: str) -> dict | None:
    path = RUNS / run / file
    return json.loads(path.read_text()) if path.exists() else None


def final(arm: str, count: int, seed: int) -> dict | None:
    for run in names(arm, count, seed):
        f = load(run, "final.json")
        if f is not None and "eval_matched" in f and f.get("steps", 0) == (0 if arm in ("alone", "band") else 5000):
            return f
    return None


def behaviour(arm: str, count: int, seed: int) -> dict | None:
    for run in names(arm, count, seed):
        b = load(run, "behaviour.json")
        if b is not None:
            return b
    return None


def seeds_of(arm: str) -> tuple[int, ...]:
    return (P.SEED,) if arm in ("alone", "band") else P.SEEDS


def mean(values: list[float]) -> float:
    return statistics.mean(values)


def cell(values: dict[int, float], digits: int = 4, all_seeds: tuple[int, ...] = P.SEEDS) -> str:
    """The mean over the seeds present; the seeds named unless they are all three."""
    if not values:
        return "-"
    text = f"{mean(list(values.values())):.{digits}f}"
    return text if tuple(values) == all_seeds else f"{text} [{', '.join(str(s) for s in values)}]"


def main_table() -> None:
    print("### Test KL and benchmark scores, by budget\n")
    print("Mean over the seeds run; a bracket names the seeds when they are not all three (42, 0, 1). KL, loss increase and "
          "top-1 agreement: 2,000 test contexts at exactly K. ARC-Easy, HellaSwag, MMLU: accuracy. IOI, MCQA: the logit "
          "difference kept, as a share of the unmodified model's.\n")
    unmodified = load("fixedkl-unmodified-qwen3-0.6b", "behaviour.json")
    for count in COUNTS:
        print(f"**{count} neurons a layer**\n")
        print("| Arm | What it is | Trained numbers | Test KL | Loss increase | Top-1 agreement | "
              + " | ".join(label for _, label in BENCHMARKS + TASKS) + " |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        for arm, label, note in ROWS:
            finals = {s: f for s in seeds_of(arm) if (f := final(arm, count, s)) is not None}
            scored = {s: b for s in seeds_of(arm) if (b := behaviour(arm, count, s)) is not None}
            if not finals:
                print(f"| {label} | {note} | - | not run | | | | | | | |")
                continue
            trained = next(iter(finals.values())).get("trained_parameters", 0)
            row = [label, note, f"{trained:,}",
                   cell({s: f["eval_matched"]["kl"] for s, f in finals.items()}),
                   cell({s: f["eval_matched"]["ce_delta"] for s, f in finals.items()}),
                   cell({s: f["eval_matched"]["top1_agreement"] for s, f in finals.items()}, 3)]
            if not scored:
                row += ["not scored"] * 5
            else:
                row += [cell({s: b["benchmarks"][key]["accuracy"] for s, b in scored.items()}, 3) for key, _ in BENCHMARKS]
                row += [cell({s: b["mib"][key]["share_kept"] for s, b in scored.items()}, 3) for key, _ in TASKS]
            print("| " + " | ".join(row) + " |")
        if unmodified is not None:
            row = ["Unmodified model", "", "0", "0", "0", "1"]
            row += [f"{unmodified['benchmarks'][key]['accuracy']:.3f}" for key, _ in BENCHMARKS] + ["1", "1"]
            print("| " + " | ".join(row) + " |")
        print()


def against() -> None:
    print("### The method against each baseline\n")
    print(f"For an arm with three seeds: the method's difference in each seed (method less arm, over the arm), their mean, "
          f"and the reading by the existing rule (lower in every seed and at least {BEATS:.0%} lower on the mean = \"beats\"; "
          f"otherwise the signed difference and no claim). For an arm with one seed: seed 42 against seed 42, no reading. "
          f"Noise: {NOISE_ONE:.1%} for one run, {NOISE_THREE:.1%} for a three-seed mean.\n")
    print("| Neurons a layer | Arm | Seeds | Arm, test KL | The method | Difference by seed | Mean of the differences | Reading |")
    print("|---|---|---|---|---|---|---|---|")
    for count in COUNTS:
        for arm, label, _ in ROWS:
            if arm == "method":
                continue
            pairs = {s: (final(arm, count, s), final("method", count, s)) for s in seeds_of(arm)}
            pairs = {s: (a["eval_matched"]["kl"], m["eval_matched"]["kl"]) for s, (a, m) in pairs.items() if a is not None and m is not None}
            if not pairs:
                continue
            each = [(m - a) / a for a, m in pairs.values()]
            average = mean(each)
            if len(pairs) == 3:
                reading = "beats" if all(e < 0 for e in each) and average <= -BEATS else "no claim"
            else:
                reading = "one seed" if len(pairs) == 1 else f"{len(pairs)} seeds"
            if average > 0:
                reading += "; **the baseline is lower**"
            print(f"| {count} | {label} | {', '.join(str(s) for s in pairs)} | {mean([a for a, _ in pairs.values()]):.4f} | "
                  f"{mean([m for _, m in pairs.values()]):.4f} | {', '.join(f'{100 * e:+.1f}%' for e in each)} | {100 * average:+.1f}% | {reading} |")
    print()


def bands() -> None:
    print("### M3: the count before any rescaling, and the two ways of scoring at exactly K\n")
    print("\"As fitted\": the bands as calibrated on the unmodified model, every layer masked at once (and, for (C), as the "
          "correction was trained). \"Each layer at K\": one factor a layer on the band widths (the brief's rule for this arm; "
          "the benchmarks are scored there). \"Total at K\": one common factor, the routine every other threshold arm is scored by.\n")
    print("| Neurons a layer | Arm | Seed | Count as fitted, a layer (smallest to largest layer) | KL as fitted | KL, each layer at K | KL, total at K | Common factor |")
    print("|---|---|---|---|---|---|---|---|")
    for count in COUNTS:
        for arm, label in (("band", "M3 (P)"), ("band_corrected", "M3 (C)")):
            for seed in seeds_of(arm):
                f = final(arm, count, seed)
                if f is None:
                    continue
                per_layer = f["eval"]["active_per_layer"]
                matched = f["eval_matched"]
                print(f"| {count} | {label} | {seed} | {f['eval']['active'] / len(per_layer):.1f} ({min(per_layer):.1f} to {max(per_layer):.1f}) | "
                      f"{f['eval']['kl']:.4f} | {matched['kl']:.4f} | {matched['common_scale']['kl']:.4f} | {matched['common_scale']['gate_scale']:.3f} |")
    print()
    rows = [(count, final("band", count, P.SEED)) for count in COUNTS]
    rows = [(count, f) for count, f in rows if f is not None and "band_calibration" in f]
    if rows:
        print("On the unmodified model's calibration tokens (the check of the fit):\n")
        print("| Neurons a layer | Calibration tokens | Values beyond each edge | A neuron's kept share over the share asked for, lowest and highest | A layer's count, lowest and highest |")
        print("|---|---|---|---|---|")
        for count, f in rows:
            c = f["band_calibration"]
            print(f"| {count} | {c['tokens']:,} | {c['values_beyond_each_edge']:,} | {min(c['share_min']) / c['kept_share']:.4f}, "
                  f"{max(c['share_max']) / c['kept_share']:.4f} | {min(c['count']):.2f}, {max(c['count']):.2f} |")
        print()


def health() -> None:
    print("### Health numbers of every trained run (reported, not acted on)\n")
    print("Probe KL: the 8 held-out contexts every run measures before its first update and at its last (at the count it "
          "trains at). Change over the last tenth: the training KL's mean over the last twentieth of the updates against the "
          "twentieth before it. A run is marked failed only if its final probe KL is above its starting one.\n")
    print("| Neurons a layer | Arm | Seed | Probe KL at the start | at the end | Validation KL at the end (400 contexts) | Training KL, change over the last tenth | Failed |")
    print("|---|---|---|---|---|---|---|---|")
    for count in COUNTS:
        for arm, label, _ in ROWS:
            if arm in ("alone", "band"):
                continue
            for seed in P.SEEDS:
                run = names(arm, count, seed)[0]
                if not (RUNS / run / "metrics.parquet").exists() or final(arm, count, seed) is None:
                    continue
                h = P.health(RUNS, run)
                change = h.get("train_kl_change_over_last_tenth")
                print(f"| {count} | {label} | {seed} | {h['probe_kl_start']:.4f} | {h['probe_kl_end']:.4f} | "
                      f"{h.get('validation_kl_end', float('nan')):.4f} | {'-' if change is None else f'{100 * change:+.1f}%'} | "
                      f"{'yes' if h['failed'] else 'no'} |")
    print()


def references() -> None:
    print("### Reference rows: released transcoders, every MLP replaced, no error term\n")
    print("Not matched to K and, for the cross-layer transcoders, on another checkpoint: no difference to the method is computed.\n")
    print("| Reference | Checkpoint | Leading BOS | Features a layer | Active a layer | Active in total | Test KL | Loss increase | Top-1 agreement | "
          + " | ".join(label for _, label in BENCHMARKS + TASKS) + " |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for label, folder in (("Per-layer transcoders (as already reported)", "fixedkl-transcoders-qwen3-0.6b"),
                          ("R1: cross-layer transcoders (reference: different checkpoint, count not matched)", "published-clt-qwen3-0.6b-base")):
        for file, bos in (("behaviour.json", "no"), ("bos-behaviour.json", "yes")):
            b = load(folder, file)
            if b is None:
                continue
            t = b["test_rows"]
            row = [label, b["model"], bos, f"{b['features_a_layer']:,}", f"{t['active'] / len(t['active_per_layer']):.1f}", f"{t['active']:.0f}",
                   f"{t['kl']:.4f}", f"{t['ce_delta']:.4f}", f"{t['top1_agreement']:.3f}"]
            row += [f"{b['benchmarks'][key]['accuracy']:.3f}" for key, _ in BENCHMARKS] + [f"{b['mib'][key]['share_kept']:.3f}" for key, _ in TASKS]
            print("| " + " | ".join(row) + " |")
    print()
    for file, bos in (("behaviour.json", "without a leading BOS"), ("bos-behaviour.json", "with a leading BOS")):
        b = load("published-clt-qwen3-0.6b-base", file)
        if b is None:
            continue
        check, clean = b["error_term_check"], b["clean_inputs"]
        print(f"- R1 {bos}: with the error term on, KL {check['kl']:.2e} and top-1 agreement {check['top1_agreement']:.4f} on "
              f"{check['contexts']} contexts. On the checkpoint's own inputs, unexplained variance {clean['fvu']:.3f} "
              f"({min(clean['fvu_per_layer']):.3f} to {max(clean['fvu_per_layer']):.3f} by layer) and {clean['active'] / len(clean['active_per_layer']):.1f} "
              f"active features a layer ({clean['active']:.0f} in total); the model card states about 23% and about 115.")
    for file, bos in (("behaviour.json", "without"), ("bos-behaviour.json", "with")):
        u = load("published-unmodified-qwen3-0.6b-base", file)
        if u is not None:
            scores = ", ".join(f"{label} {u['benchmarks'][key]['accuracy']:.3f}" for key, label in BENCHMARKS)
            print(f"- The cross-layer transcoders' checkpoint itself ({u['model']}), {bos} a leading BOS: {scores}.")
    print()


def close() -> None:
    print("### Close or not (seed 42, within 25% of the method at 64 or at 128 a layer)\n")
    print("| Arm | 64 a layer | 128 a layer | Close |")
    print("|---|---|---|---|")
    for arm, label in (("rank1", "M2"), ("distilled", "M1"), ("band_corrected", "M3 (C)")):
        try:
            verdict = P.close(RUNS, arm)
        except FileNotFoundError:
            continue
        cells = [f"{' / '.join(f'{v:.4f}' for v in verdict['cells'][c]['kl'])} against {verdict['cells'][c]['method']:.4f} "
                 f"({100 * verdict['cells'][c]['above_method']:+.1f}%)" for c in (64, 128)]
        print(f"| {label} | {cells[0]} | {cells[1]} | {'yes' if verdict['close'] else 'no'} |")
    print()


TABLES = {"main": main_table, "against": against, "bands": bands, "health": health, "references": references, "close": close}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", nargs="?", choices=sorted(TABLES))
    args = parser.parse_args()
    for name, table in TABLES.items():
        if args.what in (None, name):
            table()


if __name__ == "__main__":
    main()
