"""The improvement loop's final tables, generated from ``runs/`` (plans/archive/2026-11-27-improvement-loop.md).

    python scripts/improve_tables.py > plans/archive/2026-11-27-improvement-loop-tables.md

Test KL (``eval_matched.kl``) throughout. Mask arms keep K neurons a token on average over tokens; top-k keeps the
same count at every token. A cell that has no finished run prints "not run".
"""

import json
import statistics
from pathlib import Path

import yaml

RUNS = Path("runs")
SEEDS = (42, 0, 1)
COUNTS = {32: 896, 64: 1792, 128: 3584, 256: 7168}
MODELS = {"il06": ("Qwen3-0.6B", 3072, 40_000), "il17": ("Qwen3-1.7B", 6144, 20_000)}
RATE17 = {896: "0.0001", 1792: "0.0001", 3584: "3e-05", 7168: "3e-05"}       # top-k's and the cut-off's rate on Qwen3-1.7B


def final(name: str) -> dict | None:
    """A run's ``final.json``; or, for a run whose machine ended between training and scoring, the scoring of its
    checkpoint (``score.json``, written by scripts/score_checkpoint.py) with the multiplier's last logged value."""
    path = RUNS / name / "final.json"
    if path.exists():
        return json.loads(path.read_text())
    path = RUNS / name / "score.json"
    if not path.exists():
        return None
    out = json.loads(path.read_text())
    last = json.loads((RUNS / name / "metrics.jsonl").read_text().splitlines()[-1])
    return {**out, "from_checkpoint": True, "objective": {"active": {"final": last.get("active/coef", 0.0)}}}


def name(arm: str, test: str, k: int, seed: int) -> str:
    """The run of ``arm`` at this model, count and seed, each arm at the rate chosen for it on validation."""
    if test == "il06":
        if arm == "topk":
            return f"il06-topk-rcorr-fresh-b1-lr0.0001-K{k}-s{seed}"
        if arm == "cutoff":
            return f"il06-cutoff-track-rcorr-fresh-b1-lr{'3e-05' if k == 3584 else '0.0001'}-K{k}-s{seed}"
        if arm == "cutoff-as-built":
            return "il06-joint-cut-frozen-fresh-b1-K1792-s42" if (k, seed) == (1792, 42) else f"il06-cutoff-rcorr-fresh-b1-lr0.0001-K{k}-s{seed}"
        if arm == "form":
            return f"il06-joint-cut-bw0.5-thr0.005-fresh-b1-K{k}-s{seed}"
        if arm == "form-width-0.2":
            return f"il06-joint-cut-thr0.005-fresh-b1-K{k}-s{seed}"
        if arm == "old-joint":
            return f"il06-joint-fresh-b1-lr0.0001-K{k}-s{seed}"
        if arm == "no-correction":
            return f"il06-mask-cut-bw0.5-thr0.005-fresh-b1-K{k}-s{seed}"
        if arm == "old-mask-alone":
            return f"il06-mask-thr0.1-fresh-b1-K{k}-s{seed}"
        if arm == "topk-alone":
            return f"il06-topk-alone-K{k}-s{seed}"
    else:
        rate = RATE17[k]
        if arm == "topk":
            return f"il17-topk-rcorr-fresh-b1-lr{rate}-order0-K{k}-s42" if seed == 0 and k in (1792, 3584) else f"il17-topk-rcorr-fresh-b1-lr{rate}-K{k}-s{seed}"
        if arm == "cutoff":
            return f"il17-cutoff-track-rcorr-fresh-b1-lr{rate}-K{k}-s{seed}"
        if arm == "cutoff-as-built":
            return f"il17-cutoff-rcorr-fresh-b1-lr{'3e-05'}-K{k}-s{seed}"
        if arm == "form":
            return f"il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K{k}-s{seed}"
        if arm == "form-at-1e-4":
            return f"il17-joint-cut-bw0.5-thr0.005-fresh-b1-K{k}-s{seed}"
        if arm == "old-joint":
            return f"il17-joint-fresh-b1-lr3e-05-K{k}-s{seed}"
        if arm == "no-correction":
            return f"il17-mask-cut-bw0.5-thr0.005-fresh-b1-K{k}-s{seed}"
    return "none"


ARMS = (("topk", "Top-k + trained correction (same count at every token)"),
        ("cutoff", "Cut-off per layer, untrained, kept calibrated + trained correction"),
        ("form", "The method: per-neuron thresholds in the layer's cut-off + trained correction"),
        ("form-width-0.2", "The method with kernel width 0.2"),
        ("form-at-1e-4", "The method with the correction at 1e-4 (Qwen3-1.7B)"),
        ("old-joint", "Earlier joint arm (thresholds in each neuron's own scale)"),
        ("cutoff-as-built", "Cut-off per layer, calibrated once (count drifts)"),
        ("no-correction", "The method without the correction"),
        ("old-mask-alone", "Earlier mask alone"),
        ("topk-alone", "Top-k alone (nothing trained)"))


def kl(arm: str, test: str, k: int, seed: int) -> float | None:
    f = final(name(arm, test, k, seed))
    return None if f is None else f["eval_matched"]["kl"]


def pct(a: float, b: float) -> str:
    return f"{100 * (a - b) / b:+.1f}%"


def all_arms() -> None:
    print("## Every arm at every setting\n")
    print("Test KL, mean over the seeds run (the seeds in brackets). Trained numbers: what the optimiser updates.\n")
    for test, (model, neurons, contexts) in MODELS.items():
        print(f"### {model} ({contexts:,} contexts)\n")
        print("| Arm | Trained numbers | " + " | ".join(f"{c} a layer ({100 * c / neurons:.2f}%)" for c in COUNTS) + " |")
        print("|---|---|" + "---|" * len(COUNTS))
        for arm, label in ARMS:
            cells, trained = [], None
            for count, k in COUNTS.items():
                got = [(s, final(name(arm, test, k, s))) for s in SEEDS]
                got = [(s, f) for s, f in got if f is not None]
                if not got:
                    cells.append("not run")
                    continue
                trained = got[0][1].get("trained_parameters", trained)
                values = [f["eval_matched"]["kl"] for _, f in got]
                cells.append(f"{statistics.mean(values):.4f} [{', '.join(str(s) for s, _ in got)}]")
            if any(c != "not run" for c in cells):
                print(f"| {label} | {trained:,} | " + " | ".join(cells) + " |")
        print()


def pass_rule() -> None:
    print("## The pass rule (lower in every seed and at least 15% lower on average), three seeds\n")
    print("| Model | Neurons a layer | Top-k | Cut-off | The method | Against top-k, by seed | Mean | Reading | Against the cut-off, by seed | Mean | Reading |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        for count in (64, 128):
            k = COUNTS[count]
            v = {arm: [kl(arm, test, k, s) for s in SEEDS] for arm in ("topk", "cutoff", "form")}
            if any(x is None for values in v.values() for x in values):
                print(f"| {model} | {count} | not complete |")
                continue
            m = {arm: statistics.mean(values) for arm, values in v.items()}
            row = [model, str(count), f"{m['topk']:.4f}", f"{m['cutoff']:.4f}", f"{m['form']:.4f}"]
            for base in ("topk", "cutoff"):
                each = [(f - b) / b for f, b in zip(v["form"], v[base])]
                mean = (m["form"] - m[base]) / m[base]
                beats = all(e < 0 for e in each) and mean <= -0.15
                row += [", ".join(f"{100 * e:+.1f}%" for e in each), f"{100 * mean:+.1f}%", "beats" if beats else "neither"]
            print("| " + " | ".join(row) + " |")
    print("\nAt 32 and 256 a layer (not worse on average), three seeds:\n")
    print("| Model | Neurons a layer | Top-k | Cut-off | The method | Against top-k, by seed | Mean | Against the cut-off, by seed | Mean |")
    print("|---|---|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        for count in (32, 256):
            k = COUNTS[count]
            v = {arm: [kl(arm, test, k, s) for s in SEEDS] for arm in ("topk", "cutoff", "form")}
            if any(x is None for values in v.values() for x in values):
                print(f"| {model} | {count} | not complete |")
                continue
            m = {arm: statistics.mean(values) for arm, values in v.items()}
            row = [model, str(count), f"{m['topk']:.4f}", f"{m['cutoff']:.4f}", f"{m['form']:.4f}"]
            for base in ("topk", "cutoff"):
                row += [", ".join(pct(f, b) for f, b in zip(v["form"], v[base])), pct(m["form"], m[base])]
            print("| " + " | ".join(row) + " |")
    print()


def ablation() -> None:
    print("## Remove-one ablation (seed 42; the change against the method in brackets)\n")
    print("| Removed | " + " | ".join(f"{model}, {count}" for _, (model, _, _) in MODELS.items() for count in (64, 128)) + " |")
    print("|---|---|---|---|---|")
    for arm, label in (("form", "Nothing (the method)"), ("cutoff", "The thresholds' training (the cut-off baseline)"), ("old-joint", "The cut-off units (earlier joint arm)"),
                       ("form-width-0.2", "Kernel width 0.5 (back to 0.2)"), ("no-correction", "The correction")):
        cells = []
        for test in MODELS:
            for count in (64, 128):
                v, f = kl(arm, test, COUNTS[count], 42), kl("form", test, COUNTS[count], 42)
                cells.append("not run" if v is None else (f"{v:.4f}" if arm == "form" else f"{v:.4f} ({pct(v, f)})"))
        print(f"| {label} | " + " | ".join(cells) + " |")
    print()


LONG = {"il06": (("The method", "il06-joint-cut-bw0.5-thr0.005-fresh-b4-K3584-s42", "il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42"),
                 ("Top-k + trained correction", "il06-topk-rcorr-fresh-b4-lr0.0001-K3584-s42", "il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42"),
                 ("Cut-off, kept calibrated", "il06-cutoff-track-rcorr-fresh-b4-lr0.0001-K3584-s42", "il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42")),
        "il17": (("The method", "il17-joint-cut-bw0.5-thr0.005-fresh-b8-corr3e-05-K3584-s42", "il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42"),
                 ("Top-k + trained correction", "il17-topk-rcorr-fresh-b8-lr3e-05-K3584-s42", "il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42"))}


def long_runs() -> None:
    print("## 160,000 contexts at 128 a layer (seed 42)\n")
    print("| Model | Arm | Short run (contexts) | 160,000 contexts | Against top-k at 160,000 |")
    print("|---|---|---|---|---|")
    for test, (model, _, contexts) in MODELS.items():
        base = final(LONG[test][1][1])
        for label, long, short in LONG[test]:
            a, b = final(long), final(short)
            cell = "not run" if a is None else f"{a['eval_matched']['kl']:.4f}"
            against = "-" if a is None or base is None or label.startswith("Top-k") else pct(a["eval_matched"]["kl"], base["eval_matched"]["kl"])
            print(f"| {model} | {label} | " + ("not run" if b is None else f"{b['eval_matched']['kl']:.4f}") + f" ({contexts:,}) | {cell} | {against} |")
    g = lambda run: final(run)["eval_matched"]["kl"]
    m4, t4 = g("il06-joint-cut-thr0.005-fresh-b4-K1792-s42"), g("il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42")
    m1, t1 = g("il06-joint-cut-thr0.005-fresh-b1-K1792-s42"), g("il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42")
    print(f"\nAt 64 a layer on Qwen3-0.6B (round 5, kernel width 0.2): the method {m4:.4f} against top-k's {t4:.4f} at 160,000 contexts, "
          f"{pct(m4, t4)}; at 40,000 contexts {m1:.4f} against {t1:.4f}, {pct(m1, t1)}.\n")


def exact_count() -> None:
    print("## The best form with the same count at every token (Qwen3-0.6B, 64 a layer, seed 42)\n")
    rows = (("Top-k + trained correction, 40,000 contexts", "il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42"),
            ("Learned split of K across layers (one shift a layer), 40,000 contexts", "il06-split-lr0.01-fresh-b1-K1792-s42"),
            ("Top-k + trained correction, continued 40,000 more contexts", "il06-topk-rcorr-cont-K1792-s42"),
            ("Learned split, from the same start, continued", "il06-split-cont-lr0.01-K1792-s42"),
            ("Learned split and a trained scale per neuron, from the same start, continued", "il06-scaled-split-cont-lr0.001-K1792-s42"))
    print("| Arm | Trained numbers | Test KL |")
    print("|---|---|---|")
    for label, run in rows:
        f = final(run)
        print(f"| {label} | " + ("not run | not run |" if f is None else f"{f['trained_parameters']:,} | {f['eval_matched']['kl']:.4f} |"))
    print()


def behaviour() -> None:
    """Method 1 of plans/archive/sound-evaluation-methods-2026.md, from what every run already recorded."""
    import math
    from lsae.ops.digest import Run
    print("## Behaviour with every MLP replaced at once (the first method of `sound-evaluation-methods-2026.md`)\n")
    print("Test rows 41,000 to 43,000 of the OpenWebText token file (510,000 tokens, contexts of 256, the first position dropped), which no "
          "arm trained on; every arm trained on KL on other rows of the same text. Mean over three seeds. Per-layer columns are means over "
          "the 28 layers on the probe batch (8 contexts; 4 on Qwen3-1.7B), seed 42: reconstruction error is the fraction of variance "
          "unexplained of one layer's output with only that layer replaced; the shares are of the norm of what the replaced layer writes.\n")
    print("| Model | Neurons a layer | Arm | KL (nats) | Loss increase (nats) | Top-1 agreement | Measured count a token | Reconstruction error | "
          "Share from kept neurons | from the bypass | from the offset |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        for count in (64, 128):
            k = COUNTS[count]
            for arm, label in (("topk", "Top-k + correction"), ("cutoff", "Cut-off + correction"), ("form", "The method")):
                fs = [final(name(arm, test, k, s)) for s in SEEDS]
                if any(f is None for f in fs):
                    continue
                m = lambda key: statistics.mean(f["eval_matched"][key] for f in fs)
                r = Run(RUNS / name(arm, test, k, 42))
                layer = lambda metric: statistics.mean(r.by_layer(metric).values())
                print(f"| {model} | {count} | {label} | {m('kl'):.4f} | {m('ce_delta'):.4f} | {m('top1_agreement'):.3f} | {m('active'):.0f} | "
                      f"{layer('single_layer_fvu'):.3f} | {layer('output_share_from_kept_neurons'):.3f} | {layer('output_share_from_bypass'):.3f} | "
                      f"{layer('output_share_from_offset'):.3f} |")
    print("\nThe original model's loss on these rows: " + ", ".join(
        f"{model} {final(name('topk', test, 1792, 42))['eval_matched']['ce_clean']:.4f} nats" for test, (model, _, _) in MODELS.items()) + ".\n")
    print("### The count needed for a fixed KL (seed 42; interpolated on the logarithm of the count between the four counts run)\n")
    print("| Model | KL target | Top-k + correction | Cut-off + correction | The method |")
    print("|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        curves = {arm: [(c, kl(arm, test, k, 42)) for c, k in COUNTS.items()] for arm in ("topk", "cutoff", "form")}
        for target in ((0.3, 0.4, 0.5) if test == "il06" else (0.4, 0.5, 0.6)):
            cells = []
            for arm in ("topk", "cutoff", "form"):
                pts = [p for p in curves[arm] if p[1] is not None]
                cell = "outside the counts run"
                for (c0, k0), (c1, k1) in zip(pts, pts[1:]):
                    if k1 <= target <= k0:
                        cell = f"{math.exp(math.log(c0) + (math.log(c1) - math.log(c0)) * (math.log(k0) - math.log(target)) / (math.log(k0) - math.log(k1))):.0f} a layer"
                cells.append(cell)
            print(f"| {model} | {target} | " + " | ".join(cells) + " |")
    print("\nNot in these tables because no run recorded them: loss recovered (it needs the loss with every MLP ablated, which was not "
          "scored), and a second scoring text.\n")


def with_checkpoint(arm: str, test: str, k: int, seed: int) -> str:
    """The run of this cell whose weights are saved: the first run, or its exact repeat (``-ck``)."""
    first = name(arm, test, k, seed)
    if (RUNS / first / "checkpoint.pt").exists():
        return first
    again = first.replace("-order0-K", "-ck-K").replace("-s42", "-s0") if "order0" in first else first.replace("-K", "-ck-K")
    return again


def probing() -> None:
    """Method 2 of plans/archive/sound-evaluation-methods-2026.md: sparse probing on the 113 datasets."""
    def read(run: str) -> dict | None:
        path = RUNS / run / "probing.json"
        return json.loads(path.read_text()) if path.exists() else None

    print("## Sparse probing on the 113 binary datasets (the second method of `sound-evaluation-methods-2026.md`)\n")
    print("`sae-probes`' datasets; units are all MLP neurons of the sparse model at the last token (contexts cut to their last 256 "
          "tokens; the benchmark uses up to 1,024); the k units with the largest gap in class means on the training split, an L1 "
          "logistic regression on them, test AUC averaged over the datasets. Mean over three seeds, with the lowest and highest seed. "
          "The control is the same probe on k units drawn at random (one draw). The unmasked model is the reference with no "
          "sparsification. The audit's smallest reliable gap for one seed is 0.004 at k = 1 and 0.008 at k = 5.\n")
    arms = (("topk", "Top-k + correction"), ("cutoff", "Cut-off + correction"), ("form", "The method"))
    ks = ("1", "5", "16")
    for test, (model, _, _) in MODELS.items():
        print(f"### {model}\n")
        print("| Neurons a layer | Arm | " + " | ".join(f"k = {k}" for k in ks) + " | " + " | ".join(f"random, k = {k}" for k in ks) + " | Seeds |")
        print("|---|---|" + "---|" * (2 * len(ks) + 1))
        ref = read(f"{test}-unmasked-probe")
        if ref is not None and all(k in ref["mean_test_auc"] for k in ks):
            rand = ref.get("mean_random_test_auc", {})
            print("| all | Unmasked model | " + " | ".join(f"{ref['mean_test_auc'][k]:.4f}" for k in ks) + " | "
                  + " | ".join(f"{rand[k]:.4f}" if k in rand else "not run" for k in ks) + " | - |")
        cells = {}
        for count in (64, 128):
            for arm, label in arms:
                got = [(s, read(with_checkpoint(arm, test, COUNTS[count], s))) for s in SEEDS]
                got = [(s, r) for s, r in got if r is not None]
                if not got:
                    print(f"| {count} | {label} | " + "not run | " * (2 * len(ks)) + "- |")
                    continue
                row = []
                for key in ("mean_test_auc", "mean_random_test_auc"):
                    for k in ks:
                        v = [r[key][k] for _, r in got if k in r.get(key, {})]
                        row.append("not run" if not v else f"{statistics.mean(v):.4f} ({min(v):.4f} to {max(v):.4f})")
                        if key == "mean_test_auc":
                            cells[count, arm, k] = {s: r[key][k] for s, r in got if k in r.get(key, {})}
                print(f"| {count} | {label} | " + " | ".join(row) + f" | {', '.join(str(s) for s, _ in got)} |")
        print()
        print("The method against each baseline: ahead only if ahead in every seed and by more than 1.6 standard deviations of the "
              "seed-to-seed spread of the difference (the rule fixed before the numbers).\n")
        print("| Neurons a layer | k | Against top-k: mean difference, by seed | Reading | Against the cut-off: mean difference, by seed | Reading |")
        print("|---|---|---|---|---|---|")
        for count in (64, 128):
            for k in ks:
                row = [str(count), k]
                for base in ("topk", "cutoff"):
                    a, b = cells.get((count, "form", k), {}), cells.get((count, base, k), {})
                    seeds = [s for s in SEEDS if s in a and s in b]
                    if len(seeds) < 3:
                        row += ["not complete", "-"]
                        continue
                    d = [a[s] - b[s] for s in seeds]
                    mean, sd = statistics.mean(d), statistics.stdev(d)
                    ahead = all(x > 0 for x in d) and mean > 1.6 * sd
                    behind = all(x < 0 for x in d) and -mean > 1.6 * sd
                    row += [f"{mean:+.4f} ({', '.join(f'{x:+.4f}' for x in d)})", "ahead" if ahead else "behind" if behind else "level"]
                print("| " + " | ".join(row) + " |")
        print()


IL17 = {"topk": "il17-topk-rcorr-fresh-b1-lr3e-05", "cutoff": "il17-cutoff-track-rcorr-fresh-b1-lr3e-05",
        "form": "il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05"}
LABELS = (("topk", "Top-k + correction"), ("cutoff", "Cut-off + correction"), ("form", "The method"))


def larger_counts() -> None:
    """256 and 512 a layer on Qwen3-1.7B, seeds 0 and 1: probing and KL (asked for on 30 Nov and 1 Dec)."""
    def read(arm: str, k: int, seed: int, file: str) -> dict | None:
        path = RUNS / f"{IL17[arm]}-K{k}-s{seed}" / file
        return json.loads(path.read_text()) if path.exists() else None

    print("## Does the method probe better with more neurons kept? Qwen3-1.7B at 256 and 512 a layer\n")
    print("Seeds 0 and 1 (two seeds: the three-seed rule cannot be applied). 512 a layer is 8.33% of a layer; every arm is at 3e-5 there, "
          "not tuned. \"Better\" was fixed before the numbers: the method above both baselines in both seeds at k = 5, or at two of the "
          "three k. Mean test AUC over the 113 datasets, the two seeds in brackets; test KL beside it.\n")
    print("| Neurons a layer | Arm | k = 1 | k = 5 | k = 16 | Test KL |")
    print("|---|---|---|---|---|---|")
    for count, k in ((256, 7168), (512, 14336)):
        for arm, label in LABELS:
            pr = [read(arm, k, s, "probing.json") for s in (0, 1)]
            fn = [read(arm, k, s, "final.json") for s in (0, 1)]
            if any(x is None for x in pr + fn):
                print(f"| {count} | {label} | not run | not run | not run | not run |")
                continue
            cells = [f"{statistics.mean(v):.4f} ({v[0]:.4f}, {v[1]:.4f})" for v in ([r["mean_test_auc"][q] for r in pr] for q in ("1", "5", "16"))]
            kls = [f["eval_matched"]["kl"] for f in fn]
            print(f"| {count} | {label} | " + " | ".join(cells) + f" | {statistics.mean(kls):.4f} ({kls[0]:.4f}, {kls[1]:.4f}) |")
    print()
    print("| Neurons a layer | k | The method less top-k (seed 0, seed 1) | Less the cut-off (seed 0, seed 1) | Above both in both seeds |")
    print("|---|---|---|---|---|")
    for count, k in ((256, 7168), (512, 14336)):
        wins = 0
        for q in ("1", "5", "16"):
            v = {arm: [read(arm, k, s, "probing.json") for s in (0, 1)] for arm, _ in LABELS}
            if any(x is None for values in v.values() for x in values):
                continue
            d = {base: [v["form"][i]["mean_test_auc"][q] - v[base][i]["mean_test_auc"][q] for i in (0, 1)] for base in ("topk", "cutoff")}
            both = all(x > 0 for values in d.values() for x in values)
            wins += both
            print(f"| {count} | {q} | {d['topk'][0]:+.4f}, {d['topk'][1]:+.4f} | {d['cutoff'][0]:+.4f}, {d['cutoff'][1]:+.4f} | {'yes' if both else 'no'} |")
    print("\nNot better at 256 and not better at 512: at neither count is the method above both baselines in both seeds at any k.\n")


def qwen25() -> None:
    print("## Qwen2.5-0.5B: the three arms as trained for the circuit evaluation (test KL; no rate tuned on this model)\n")
    print("| Neurons a layer | Seed | Top-k + correction | Cut-off + correction | The method | Against top-k | Against the cut-off |")
    print("|---|---|---|---|---|---|---|")
    arms = {"topk": "il05-topk-rcorr-fresh-b1-lr0.0001", "cutoff": "il05-cutoff-track-rcorr-fresh-b1-lr0.0001", "form": "il05-joint-cut-bw0.5-thr0.005-fresh-b1"}
    for count, k, seeds in ((64, 1536, SEEDS), (128, 3072, SEEDS[:1])):
        for s in seeds:
            f = {a: final(f"{n}-K{k}-s{s}") for a, n in arms.items()}
            if any(x is None for x in f.values()):
                continue
            v = {a: x["eval_matched"]["kl"] for a, x in f.items()}
            print(f"| {count} | {s} | {v['topk']:.4f} | {v['cutoff']:.4f} | {v['form']:.4f} | {pct(v['form'], v['topk'])} | {pct(v['form'], v['cutoff'])} |")
    print()


def circuits() -> None:
    """Method 3 of plans/archive/sound-evaluation-methods-2026.md, on MIB's tasks for Qwen2.5-0.5B."""
    folder = RUNS / "circuits-qwen2.5-0.5b"
    print("## Circuit faithfulness on MIB's tasks, Qwen2.5-0.5B, circuits of MLP hidden neurons (the third method)\n")
    print("MIB's data, metric (logit of the clean answer less the counterfactual's answer at the last token), ablation (outside the "
          "circuit, the activation on the counterfactual prompt at every position), ten sizes and areas, on its public test split; "
          "rankings made on its training rows only. **Not comparable with MIB's published scores:** a circuit here is one fixed set of "
          "MLP hidden neurons (116,736 in all, attention never ablated, a size is a share of MLP neurons), where MIB's circuits are "
          "edges between attention heads and MLPs. CPR: area under the faithfulness curve, read from the ranking by signed score "
          "(higher is better). CMD: area between the curve and 1, from the ranking by absolute score (lower is better; 0 is a circuit "
          "that restores the model's behaviour exactly at every size). A mask's ranking is how often it keeps a neuron on the task's "
          "clean prompts.\n")
    arms = (("joint-cut-bw0.5-thr0.005-fresh-b1", "The method's mask"), ("cutoff-track-rcorr-fresh-b1-lr0.0001", "The cut-off baseline's mask"),
            ("topk-rcorr-fresh-b1-lr0.0001", "Top-k's mask"))
    for task, title in (("ioi", "Indirect object identification"), ("mcqa", "Multiple-choice question answering")):
        path = folder / f"{task}-test.json"
        if not path.exists():
            print(f"### {title}\n\nnot run\n")
            continue
        r = json.loads(path.read_text())
        rk = r["rankings"]
        print(f"### {title} ({r['score_examples']} test examples; rankings from {r['train_examples']} training examples)\n")
        print("| Ranking of the MLP neurons | CPR | CMD | Faithfulness at 1% | at 10% | at 50% | Seeds |")
        print("|---|---|---|---|---|---|---|")

        def row(label: str, keys: list[str], seeds: str) -> None:
            got = [rk[k] for k in keys if k in rk]
            if not got:
                print(f"| {label} | not run | not run | not run | not run | not run | - |")
                return
            def cell(values):
                return f"{statistics.mean(values):.3f}" + (f" ({min(values):.3f} to {max(values):.3f})" if len(values) > 1 else "")
            f = lambda i: cell([g["by_absolute_score"]["faithfulness"][i] for g in got])
            print(f"| {label} | {cell([g['cpr'] for g in got])} | {cell([g['cmd'] for g in got])} | {f(3)} | {f(6)} | {f(8)} | {seeds} |")

        for name_ in sorted(k for k in rk if k.startswith("attribution")):
            row(name_.capitalize() + " on MLP neurons", [name_], "-")
        row("Activation gap between clean and counterfactual", ["activation gap"], "-")
        for count, k, seeds in ((64, 1536, SEEDS), (128, 3072, SEEDS[:1])):
            for arm, label in arms:
                row(f"{label}, {count} a layer", [f"kept by il05-{arm}-K{k}-s{s}" for s in seeds], ", ".join(map(str, seeds)))
        row("Random order", sorted(k for k in rk if k.startswith("random")), "3 orders")
        print()
        form, reads = arms[0][0], []
        for arm, label in arms[1:]:
            pairs = [(rk.get(f"kept by il05-{form}-K1536-s{s}"), rk.get(f"kept by il05-{arm}-K1536-s{s}")) for s in SEEDS]
            if any(a is None or b is None for a, b in pairs):
                continue
            d = [a["cmd"] - b["cmd"] for a, b in pairs]
            verdict = "better (lower CMD on all three seeds)" if all(x < 0 for x in d) else "worse (higher CMD on all three seeds)" if all(x > 0 for x in d) else "not separated"
            reads.append(f"against {label.lower()}: CMD differences by seed {', '.join(f'{x:+.3f}' for x in d)}: {verdict}")
        if reads:
            print("The method's mask at 64 a layer, by the rule fixed before the numbers; " + "; ".join(reads) + ".\n")


# ----------------------------------------------------------------------------------- Qwen3-8B (the co-author's cluster, 5 to 7 Dec)


LAYERS8 = 36
ARMS8 = (("topk", "Top-k + correction", "il8-topk-rcorr-fresh-b1-lr3e-05"), ("cutoff", "Cut-off + correction", "il8-cutoff-track-rcorr-fresh-b1-lr3e-05"),
         ("form", "The method", "il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05"))


def run8(arm: str, count: int, seed: int) -> str:
    return f"{dict((a, stem) for a, _, stem in ARMS8)[arm]}-K{count * LAYERS8}-s{seed}"


def control_row(label: str, run: str, k: int) -> str | None:
    """One run's count control: the highest 50-step mean count and the highest multiplier in the first 1,000 steps, the
    mean threshold at the end, the count over the last 500 steps, the multiplier at the end, the scale scoring solved,
    and the validation KL at the count the mask trained at beside that count."""
    f = final(run)
    path = RUNS / run / "metrics.jsonl"
    if f is None or not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    early = [r for r in rows if r["step"] < 1000]
    windows = [statistics.mean(r["active"] for r in early[i:i + 50]) for i in range(0, len(early), 50)]
    tail = [r["active"] for r in rows[-500:]]
    own = f["validation"][-1]
    scale = f"{f['eval_matched']['gate_scale']:.3f}" if "eval_matched" in f else "not solved"
    multiplier = f.get("objective", {}).get("active", {}).get("final")      # absent for an arm with no count term (the cut-off baseline)
    peak = "-" if multiplier is None else f"{max(r.get('active/coef', 0) for r in early):.1f}"
    return (f"| {label} | {max(windows) / k:.2f} | {peak} | {rows[-1].get('threshold_mean', float('nan')):.2f} | "
            f"{statistics.mean(tail) / k:.2f} | {'-' if multiplier is None else format(multiplier, '.2f')} | {scale} | {own['kl']:.4f} | {own['active'] / k:.2f} |")


def cluster8() -> None:
    import math
    print("## Qwen3-8B (36 layers of 12,288 neurons; 20,000 contexts, 4 an update; every arm's correction at 3e-5, not tuned)\n")
    print("Run by the co-author on a cluster of 80 GB GPUs with `scripts/cluster/start_here.sh` (commit 3864c4c, 5 to 7 Dec); "
          "results from the private dataset `lsae-cluster`. Test KL at exactly K (the same test rows as the other models). Mask "
          "arms keep K neurons a token on average over tokens; top-k keeps the same count at every token.\n")
    print("| Neurons a layer | Top-k, by seed (42, 0, 1) | Cut-off, by seed | The method, by seed | Method against top-k, by seed | Mean | Method against the cut-off, by seed | Mean | Cut-off against top-k, mean |")
    print("|---|---|---|---|---|---|---|---|---|")
    for count in (32, 64, 128, 256):
        v = {arm: [(s, final(run8(arm, count, s))) for s in SEEDS] for arm, _, _ in ARMS8}
        v = {arm: [(s, f["eval_matched"]["kl"]) for s, f in got if f is not None] for arm, got in v.items()}
        if not all(v.values()):
            continue
        m = {arm: statistics.mean(x for _, x in vals) for arm, vals in v.items()}
        cells = [", ".join(f"{x:.4f}" for _, x in v[arm]) for arm, _, _ in ARMS8]
        row = [str(count)] + cells
        for base in ("topk", "cutoff"):
            row += [", ".join(pct(f, b) for (_, f), (_, b) in zip(v["form"], v[base])), pct(m["form"], m[base])]
        row.append(pct(m["cutoff"], m["topk"]))
        print("| " + " | ".join(row) + " |")
    print("\nPass rule (lower in every seed and at least 15% lower on average) at 64 and 128 a layer: the method does not beat "
          "top-k and is not lower than the cut-off baseline. At 32 and 256 a layer there is one seed.\n")
    print("### Where the method's runs trained (Qwen3-8B)\n")
    print("The method's multiplier holds the count from above only. Columns: the highest mean count over a window of 50 steps, "
          "and the highest multiplier, in the first 1,000 steps; the mean threshold at the end (in units of the layer's cut-off; "
          "it starts at 1); the mean count over the last 500 steps, as a share of K; the multiplier at the end; the common scale "
          "on the thresholds that scoring solved to reach exactly K (1 means the mask is scored as it trained); validation KL at "
          "the count the mask trained at (gate 1, step 5,000) beside its count. For comparison, the same columns on the smaller models (seed 42).\n")
    print("| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) |")
    print("|---|---|---|---|---|---|---|---|---|")

    def row(label: str, run: str, k: int) -> None:
        line = control_row(label, run, k)
        if line is not None:
            print(line)

    for count in (32, 64, 128, 256):
        for s in SEEDS:
            row(f"Qwen3-8B, {count} a layer, seed {s}", run8("form", count, s), count * LAYERS8)
    row("Qwen3-1.7B, 64 a layer, seed 42", "il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K1792-s42", 1792)
    row("Qwen3-1.7B, 128 a layer, seed 42", "il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K3584-s42", 3584)
    row("Qwen3-0.6B, 64 a layer, seed 42", "il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s42", 1792)
    row("Qwen3-0.6B, 128 a layer, seed 42", "il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K3584-s42", 3584)
    print("\n### The method at the count it trained at, against the baselines at that count (Qwen3-8B, seed 42, validation)\n")
    print("The baselines' validation KL at the gate they train with (the same 400 validation rows as the method's number), "
          "interpolated linearly in KL against the logarithm of the count between the four counts run, at the method's own "
          "count. One seed; the baselines' curves are of runs each trained at its own K.\n")
    print("| Method trained for | Its own count a layer | Its validation KL there | Top-k at that count | Cut-off at that count | Against top-k | Against the cut-off |")
    print("|---|---|---|---|---|---|---|")
    curves = {arm: [(c, final(run8(arm, c, 42))) for c in (32, 64, 128, 256)] for arm in ("topk", "cutoff")}
    # the same validation rows and gate as the method's own-count number: the last entry of ``validation``
    curves = {arm: [(f["validation"][-1]["active"] / LAYERS8, f["validation"][-1]["kl"]) for c, f in pts if f is not None] for arm, pts in curves.items()}

    def at(arm: str, count: float) -> float | None:
        pts = curves[arm]
        for (c0, k0), (c1, k1) in zip(pts, pts[1:]):
            if c0 <= count <= c1:
                return k0 + (k1 - k0) * (math.log(count) - math.log(c0)) / (math.log(c1) - math.log(c0))
        return None

    for count in (32, 64, 128, 256):
        f = final(run8("form", count, 42))
        if f is None:
            continue
        own = f["validation"][-1]
        c = own["active"] / LAYERS8
        t, u = at("topk", c), at("cutoff", c)
        print(f"| {count} a layer | {c:.1f} | {own['kl']:.4f} | " + ("outside the counts run" if t is None else f"{t:.4f}") + " | "
              + ("outside the counts run" if u is None else f"{u:.4f}") + " | " + ("-" if t is None else pct(own["kl"], t)) + " | "
              + ("-" if u is None else pct(own["kl"], u)) + " |")
    print()


# ----------------------------------------------------------------------------------- the count control repaired (7 to 8 Dec)

REPAIR = (("Qwen3-0.6B", 64, 1792, {"topk": "il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42", "cutoff": "il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42",
                                    "form": "il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42", "tracked": "il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42"}),
          ("Qwen3-1.7B", 64, 1792, {"topk": "il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42", "cutoff": "il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42",
                                    "form": "il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42",
                                    "tracked": "il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42"}),
          ("Qwen3-8B", 64, 2304, {"topk": run8("topk", 64, 42), "cutoff": run8("cutoff", 64, 42), "form": run8("form", 64, 42),
                                  "tracked": "il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42"}),
          ("Qwen3-8B", 128, 4608, {"topk": run8("topk", 128, 42), "cutoff": run8("cutoff", 128, 42), "form": run8("form", 128, 42),
                                   "tracked": "il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42"}))


def repair() -> None:
    print("### The method with its cut-off following the batch (seed 42)\n")
    print("One change from the method: each layer's cut-off moves 5% of the way, every batch, to the magnitude that would keep "
          "K / layers neurons a token on that batch (the tracked baseline's own setting; nothing else changed, nothing tuned). "
          "KL at exactly K; mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. "
          "One seed: an indication, not the pass rule.\n")
    print("| Model | Neurons a layer | Split | Top-k + correction | Tracked cut-off + correction | The method | The method, cut-off tracked | Tracked form against the method | Against top-k | Against the tracked cut-off |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for model, count, k, runs in REPAIR:
        f = {arm: final(run) for arm, run in runs.items()}
        if f["tracked"] is None:
            continue
        if "eval_matched" not in f["tracked"]:
            # scored from its checkpoint with the thresholds as trained (no scale solved): its test KL at its own count
            # against the others at exactly K; on validation, the first rows with every arm's gate as trained
            t = f["tracked"]
            share = t["eval"]["active"] / k
            v = {arm: x["eval_matched"]["kl"] for arm, x in f.items() if arm != "tracked"}
            mine = t["eval"]["kl"]
            print(f"| {model} | {count} | test; the tracked form as trained, at {share:.3f} K | {v['topk']:.4f} | {v['cutoff']:.4f} | {v['form']:.4f} | {mine:.4f} | "
                  f"{pct(mine, v['form'])} | {pct(mine, v['topk'])} | {pct(mine, v['cutoff'])} |")
            w = {arm: x["validation"][-1] for arm, x in f.items()}
            mine = w["tracked"]["kl"]
            form = f"{w['form']['kl']:.4f} (at {w['form']['active'] / k:.2f} K)"
            print(f"| {model} | {count} | validation, the first 400 rows, every arm as trained; the tracked form at {w['tracked']['active'] / k:.3f} K | "
                  f"{w['topk']['kl']:.4f} | {w['cutoff']['kl']:.4f} | {form} | {mine:.4f} | - | {pct(mine, w['topk']['kl'])} | {pct(mine, w['cutoff']['kl'])} |")
            continue
        for split, get in (("validation", lambda x: x["validation_at_k"]["kl"]), ("test", lambda x: x["eval_matched"]["kl"])):
            v = {arm: get(x) for arm, x in f.items()}
            print(f"| {model} | {count} | {split} | {v['topk']:.4f} | {v['cutoff']:.4f} | {v['form']:.4f} | {v['tracked']:.4f} | "
                  f"{pct(v['tracked'], v['form'])} | {pct(v['tracked'], v['topk'])} | {pct(v['tracked'], v['cutoff'])} |")
    print("\nThe count's control (columns as in \"Where the method's runs trained\"):\n")
    print("| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for model, count, k, runs in REPAIR:
        for arm, label in (("form", "the method"), ("tracked", "cut-off tracked")):
            line = control_row(f"{model}, {count} a layer, {label}", runs[arm], k)
            if line is not None and final(runs["tracked"]) is not None:
                print(line)
    late = [f"{model} at {count} a layer" for model, count, k, runs in REPAIR if (final(runs["tracked"]) or {}).get("from_checkpoint")]
    if late:
        print(f"\nScored from its checkpoint by `scripts/score_checkpoint.py` (the machine reached its deadline after training and "
              f"before the run's own scoring finished; the same scoring function on the same test rows, with the thresholds as "
              f"trained and no scale solved, for lack of time): the tracked form on {', '.join(late)}. Where both were scored, "
              f"the two readings agree: " + "; ".join(
                  f"{model} at {count} a layer {final(runs['tracked'])['eval']['kl']:.4f} as trained against {final(runs['tracked'])['eval_matched']['kl']:.4f} at exactly K"
                  for model, count, k, runs in REPAIR if final(runs["tracked"]) is not None and "eval_matched" in final(runs["tracked"]) and "eval" in final(runs["tracked"])) + ".")


# ----------------------------------------------------------------------------------- the stable recipe on the large models (9 Dec)

STABLE = {"il14": ("Qwen3-14B", 40, "2e-05", "40 layers of 17,408 neurons; 20,000 contexts, four batches of one context an update; every arm's correction at 2e-5"),
          "il8": ("Qwen3-8B", 36, "3e-05", "36 layers of 12,288 neurons; 20,000 contexts, two batches of two contexts an update; every arm's correction at 3e-5")}
STABLE_ARMS = (("topk", "Top-k + correction", "topk-rcorr-fresh-b1-lr{rate}-clip10"), ("cutoff", "Tracked cut-off + correction", "cutoff-track-rcorr-fresh-b1-lr{rate}-clip10"),
               ("form", "The method, cut-off tracked", "joint-cut-track-bw0.5-thr0.005-fresh-b1-corr{rate}-clip10"))


def stable_run(test: str, arm: str, count: int, seed: int) -> str:
    _, layers, rate, _ = STABLE[test]
    return f"{test}-{dict((a, stem) for a, _, stem in STABLE_ARMS)[arm].format(rate=rate)}-K{count * layers}-s{seed}"


def stable(test: str) -> None:
    model, layers, _, setting = STABLE[test]
    print(f"### {model} in the stable recipe ({setting}, every update's gradient norm clipped at 10)\n")
    print("The frozen model in half precision; the method with its cut-off following the batch. KL at exactly K; mask arms keep K "
          "neurons a token on average over tokens; top-k keeps the same count at every token. A cell is empty until its run has finished.\n")
    print("| Neurons a layer | Seed | Split | Top-k + correction | Tracked cut-off + correction | The method, cut-off tracked | Method against top-k | Method against the tracked cut-off | Tracked cut-off against top-k |")
    print("|---|---|---|---|---|---|---|---|---|")
    for count in (32, 64, 128, 256):
        for seed in SEEDS:
            f = {arm: final(stable_run(test, arm, count, seed)) for arm, _, _ in STABLE_ARMS}
            if not any(f.values()):
                continue
            for split, get in (("validation", lambda x: x["validation_at_k"]["kl"]), ("test", lambda x: x["eval_matched"]["kl"])):
                v = {arm: (get(x) if x is not None else None) for arm, x in f.items()}
                cell = lambda a: "-" if v[a] is None else f"{v[a]:.4f}"                                  # noqa: E731
                against = lambda a, b: "-" if v[a] is None or v[b] is None else pct(v[a], v[b])          # noqa: E731
                print(f"| {count} | {seed} | {split} | {cell('topk')} | {cell('cutoff')} | {cell('form')} | {against('form', 'topk')} | "
                      f"{against('form', 'cutoff')} | {against('cutoff', 'topk')} |")
    print("\nThe count's control and the run's health (columns as in \"Where the method's runs trained\"; windows of 50 steps; the gradient norm is an update's before the clip):\n")
    print("| Run | Highest count in the first 1,000 steps (times K) | Highest multiplier there | Mean threshold at the end | Count over the last 500 steps (share of K) | Multiplier at the end | Scale solved at scoring | Validation KL at its own count | Its own count (share of K) | Highest 50-step mean of the training KL after step 100 (nats) | Median and highest gradient norm after step 100 | Share of updates clipped | Peak memory (GiB) | Hours of training |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for count in (32, 64, 128, 256):
        for seed in SEEDS:
            for arm, label, _ in STABLE_ARMS:
                run = stable_run(test, arm, count, seed)
                f = final(run)
                if f is None:
                    continue
                rows = [json.loads(line) for line in (RUNS / run / "metrics.jsonl").read_text().splitlines()]
                late = [r["kl"] for r in rows if r["step"] >= 100]
                worst = max(statistics.mean(late[i:i + 50]) for i in range(0, len(late) - 49, 50))
                norms = sorted(r["grad_norm"] for r in rows if r["step"] >= 100)
                more = (f" {worst:.2f} | {norms[len(norms) // 2]:.1f}, {norms[-1]:.0f} | {sum(n > 10 for n in norms) / len(norms):.3f} | "
                        f"{f.get('peak_memory_gb') or float('nan'):.1f} | {f['train_seconds'] / 3600:.2f} |")
                name = f"{model}, {count} a layer, seed {seed}, {label[0].lower() + label[1:]}"
                if arm == "topk":      # no thresholds, no multiplier: its count is K at every token
                    print(f"| {name} | 1.00 | - | - | 1.00 | - | 1.000 | {f['validation'][-1]['kl']:.4f} | 1.00 |" + more)
                    continue
                line = control_row(name, run, count * layers)
                if line is not None:
                    print(line + more)


FIRST8 = (("topk", "Top-k + correction", "il8-topk-rcorr-fresh-b1-lr3e-05"), ("cutoff", "Tracked cut-off + correction", "il8-cutoff-track-rcorr-fresh-b1-lr3e-05"),
          ("form", "The method, cut-off tracked", "il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05"))


def last_updates(run: str, updates: int = 500) -> float | None:
    """The mean training KL over a run's last ``updates`` updates, from its log; None unless the log reaches the last step.
    The reading left for a run that trained to the end and has no score."""
    path = RUNS / run / "metrics.jsonl"
    config = RUNS / run / "config.yaml"
    if not path.exists() or not config.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    c = yaml.safe_load(config.read_text())
    steps = c["optim"]["train_contexts"] // (c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1))
    if not rows or rows[-1]["step"] < steps - 1 or steps < 1000:      # not to the end, or a check's short run under a real run's name
        return None
    return statistics.mean(r["kl"] for r in rows[-updates:])


def stable_beside_first() -> None:
    """Qwen3-8B: the stable recipe's runs beside the first recipe's runs of the same seed (the cluster's of 5 to 7 Dec and
    the repair's of 8 Dec), on the test KL and on the training KL of the last 500 updates."""
    _, layers, rate, _ = STABLE["il8"]
    cells = [(count, seed) for count in (32, 64, 128, 256) for seed in SEEDS
             if any(last_updates(stable_run("il8", arm, count, seed)) is not None for arm, _, _ in STABLE_ARMS)]
    if not cells:
        return

    def test_kl(run: str) -> tuple[float | None, str]:
        f = final(run)
        if f is None:
            return None, "-"
        if "eval_matched" in f:
            return f["eval_matched"]["kl"], f"{f['eval_matched']['kl']:.4f}"
        return f["eval"]["kl"], f"{f['eval']['kl']:.4f} (as trained)"

    print("\nQwen3-8B's stable-recipe runs beside the first recipe's runs of the same seed (test KL at exactly K; the first recipe is "
          "not clipped and has the frozen model in single precision; \"as trained\" is a run scored from its checkpoint with no scale "
          "solved, its count within 0.2% of K):\n")
    print("| Neurons a layer | Seed | Top-k, first recipe | Tracked cut-off, first recipe | The method, cut-off not tracked, first recipe | "
          "The method, cut-off tracked, first recipe | The method, cut-off tracked, stable recipe | Stable method against first-recipe top-k | "
          "Stable method against first-recipe cut-off | Stable method against its first-recipe run |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for count, seed in cells:
        k = count * layers
        runs = {"topk": f"il8-topk-rcorr-fresh-b1-lr{rate}-K{k}-s{seed}", "cutoff": f"il8-cutoff-track-rcorr-fresh-b1-lr{rate}-K{k}-s{seed}",
                "untracked": f"il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr{rate}-K{k}-s{seed}",
                "tracked": f"il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr{rate}-K{k}-s{seed}", "stable": stable_run("il8", "form", count, seed)}
        v = {key: test_kl(run) for key, run in runs.items()}
        against = lambda b: "-" if v["stable"][0] is None or v[b][0] is None else pct(v["stable"][0], v[b][0])          # noqa: E731
        print(f"| {count} | {seed} | " + " | ".join(v[key][1] for key in ("topk", "cutoff", "untracked", "tracked", "stable"))
              + f" | {against('topk')} | {against('cutoff')} | {against('tracked')} |")
    print("\nThe training KL over a run's last 500 updates (nats; the contexts are new to the run, and no scoring is involved; the one "
          "reading of a run that trained to its last step and has no score):\n")
    print("| Neurons a layer | Seed | Arm | First recipe | Stable recipe | Stable against first | Scored in the stable recipe |")
    print("|---|---|---|---|---|---|---|")
    for count, seed in cells:
        k = count * layers
        for arm, label, stem in FIRST8:
            first, second = last_updates(f"{stem}-K{k}-s{seed}"), last_updates(stable_run("il8", arm, count, seed))
            if first is None and second is None:
                continue
            show = lambda x: "-" if x is None else f"{x:.4f}"          # noqa: E731
            scored = "-" if second is None else ("yes" if final(stable_run("il8", arm, count, seed)) is not None else "no")
            print(f"| {count} | {seed} | {label} | {show(first)} | {show(second)} | {'-' if first is None or second is None else pct(second, first)} | {scored} |")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["cluster8"]:      # only the Qwen3-8B section, for the report's marked block
        cluster8()
        raise SystemExit
    if sys.argv[1:] == ["repair"]:        # only the repaired count control, for the report's marked block
        repair()
        raise SystemExit
    if sys.argv[1:] in (["stable14"], ["stable8"]):       # one large model in the stable recipe, for the report's marked blocks
        stable("il14" if sys.argv[1] == "stable14" else "il8")
        if sys.argv[1] == "stable8":
            stable_beside_first()
        raise SystemExit
    print("# Improvement loop: tables\n")
    print("Generated by `scripts/improve_tables.py` from `runs/`. Test KL from the original model. Mask arms keep K neurons a token "
          "**on average over tokens**; top-k keeps the same count at every token. Each arm is at the correction's rate chosen for it on "
          "validation. Every run is still improving at the end of training.\n")
    pass_rule()
    all_arms()
    ablation()
    long_runs()
    exact_count()
    behaviour()
    probing()
    larger_counts()
    circuits()
    qwen25()
    cluster8()
    repair()
    stable("il8")
    stable_beside_first()
    stable("il14")
