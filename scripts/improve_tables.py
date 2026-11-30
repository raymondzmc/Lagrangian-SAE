"""The improvement loop's final tables, generated from ``runs/`` (plans/2026-11-27-improvement-loop.md).

    python scripts/improve_tables.py > plans/2026-11-27-improvement-loop-tables.md

Test KL (``eval_matched.kl``) throughout. Mask arms keep K neurons a token on average over tokens; top-k keeps the
same count at every token. A cell that has no finished run prints "not run".
"""

import json
import statistics
from pathlib import Path

RUNS = Path("runs")
SEEDS = (42, 0, 1)
COUNTS = {32: 896, 64: 1792, 128: 3584, 256: 7168}
MODELS = {"il06": ("Qwen3-0.6B", 3072, 40_000), "il17": ("Qwen3-1.7B", 6144, 20_000)}
RATE17 = {896: "0.0001", 1792: "0.0001", 3584: "3e-05", 7168: "3e-05"}       # top-k's and the cut-off's rate on Qwen3-1.7B


def final(name: str) -> dict | None:
    path = RUNS / name / "final.json"
    return json.loads(path.read_text()) if path.exists() else None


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
    """Method 1 of plans/sound-evaluation-methods-2026.md, from what every run already recorded."""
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


if __name__ == "__main__":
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
