"""Tables of the fixed-KL and task-behaviour task (plans/archive/2026-12-03-fixed-kl-and-task-behaviour.md), from ``runs/``.

    python scripts/fixedkl_tables.py > plans/archive/2026-12-03-fixed-kl-and-task-behaviour-tables.md

Test KL (``eval_matched.kl``) throughout. Mask arms keep K neurons a token on average over tokens; top-k keeps the
same count at every token. Counts needed for a target KL are interpolated linearly in KL against the logarithm of the
count, between the counts run (32, 64, 128 and 256 a layer); nothing is extrapolated.
"""

import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from improve_tables import COUNTS, MODELS, RUNS, SEEDS, final, kl, name, with_checkpoint  # noqa: E402

SHORT = {"il06": "0.6b", "il17": "1.7b"}
NOISE = {"il06": (0.043, 0.029), "il17": (0.14, 0.094)}      # the brief's noise lines: one seed, three-seed mean

ARMS3 = (("topk", "Top-k + trained correction (tuned; same count at every token)"),
         ("cutoff", "Tracked cut-off + trained correction"),
         ("form", "The method"))


def needed(points: list[tuple[int, float]], target: float) -> float | None:
    """Neurons a layer at which the curve (count, KL), KL falling with the count, crosses ``target``: linear in KL
    against log count between the two counts either side; None outside the counts run."""
    pts = sorted(p for p in points if p[1] is not None)
    for (c0, k0), (c1, k1) in zip(pts, pts[1:]):
        if k1 <= target <= k0:
            if k0 == k1:
                return float(c0)
            return math.exp(math.log(c0) + (math.log(c1) - math.log(c0)) * (k0 - target) / (k0 - k1))
    return None


def curve(arm: str, test: str, seed: int | None) -> list[tuple[int, float | None]]:
    """(count, test KL) at the four counts: one seed, or the mean over the three seeds (None if any is missing)."""
    out = []
    for count, k in COUNTS.items():
        if seed is not None:
            out.append((count, kl(arm, test, k, seed)))
        else:
            values = [kl(arm, test, k, s) for s in SEEDS]
            out.append((count, None if any(v is None for v in values) else statistics.mean(values)))
    return out


def cell(arm: str, test: str, target: float) -> str:
    mean = needed(curve(arm, test, None), target)
    each = [needed(curve(arm, test, s), target) for s in SEEDS]
    if mean is None:
        return "outside the counts run"
    inside = [e for e in each if e is not None]
    spread = f"{min(inside):.0f} to {max(inside):.0f}" if inside else "-"
    if len(inside) < len(each):
        spread += f"; {len(each) - len(inside)} seed(s) outside"
    return f"{mean:.0f} ({spread})"


def targets(test: str) -> list[tuple[str, float]]:
    """The reference KLs of this model: tuned top-k's three-seed test mean at 64 and at 128 a layer, then the
    references of steps 3 and 4 when their runs exist."""
    out = []
    for count in (64, 128):
        values = [kl("topk", test, COUNTS[count], s) for s in SEEDS]
        if all(v is not None for v in values):
            out.append((f"Tuned top-k + trained correction at {count} a layer", statistics.mean(values)))
    for count in (64, 128):
        for form, label in PUBLISHED:
            f = final(published_name(test, count, form))
            if f is not None:
                out.append((f"{label} at {count} a layer (seed 42)", f["eval_matched"]["kl"]))
    t = jload(RUNS / f"fixedkl-transcoders-qwen3-{SHORT[test]}" / "behaviour.json")
    if t is not None:
        out.append((f"Transcoders {TRANSCODERS[test]} as released ({t['test_rows']['active']:.0f} active features a token, "
                    f"{t['test_rows']['active'] / 28:.1f} a layer)", t["test_rows"]["kl"]))
    return out


def fixed_kl() -> None:
    print("## Active neurons a layer needed to reach a reference's KL\n")
    print("Test KL. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at every token. Each cell "
          "is the count at which the arm's three-seed mean curve reaches the target, interpolated linearly in KL against the "
          "logarithm of the count between the counts run (32, 64, 128, 256 a layer); in brackets the range over the three seeds, "
          "each seed's own curve interpolated the same way. \"Outside the counts run\" is not extrapolated.\n")
    print("| Model | Reference | Target KL | " + " | ".join(label for _, label in ARMS3) + " | The method against tuned top-k |")
    print("|---|---|---|" + "---|" * len(ARMS3) + "---|")
    for test, (model, _, _) in MODELS.items():
        for label, target in targets(test):
            cells = [cell(arm, test, target) for arm, _ in ARMS3]
            t, f = needed(curve("topk", test, None), target), needed(curve("form", test, None), target)
            ratio = "-" if t is None or f is None else f"{f / t:.2f} times the count"
            print(f"| {model} | {label} | {target:.4f} | " + " | ".join(cells) + f" | {ratio} |")
    print()
    print("The three-seed test means the curves are made from:\n")
    print("| Model | Arm | " + " | ".join(f"{c} a layer" for c in COUNTS) + " |")
    print("|---|---|" + "---|" * len(COUNTS))
    for test, (model, _, _) in MODELS.items():
        for arm, label in ARMS3:
            print(f"| {model} | {label} | " + " | ".join("not complete" if v is None else f"{v:.4f}" for _, v in curve(arm, test, None)) + " |")
    print()


# ----------------------------------------------------------------------------------- step 4: top-k as published


PUBLISHED = (("recon", "Published top-k, re-mixing and offset"), ("reconskip", "Published top-k, re-mixing, bypass and offset"))
TRANSCODERS = {"il06": "mwhanna/qwen3-0.6b-transcoders-lowl0", "il17": "mwhanna/qwen3-1.7b-transcoders-lowl0"}


def published_name(test: str, count: int, form: str, budget: int = 1, seed: int = 42) -> str:
    return f"{test}-topk-pub-{form}-fresh-b{budget}-K{COUNTS[count]}-s{seed}"


def jload(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def last_metric(run: str, key: str, share: float = 0.1) -> float | None:
    path = RUNS / run / "metrics.jsonl"
    if not path.exists():
        return None
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if key in r]
    tail = rows[-max(1, int(len(rows) * share)):]
    return statistics.mean(r[key] for r in tail) if tail else None


def published() -> None:
    print("## Top-k + trained correction as published (step 4), seed 42\n")
    print("Validation KL at exactly K (what is chosen on) and test KL; both arms keep the same count at every token. The FVU is "
          "the training loss's mean per-layer term over the last 10% of logged steps (the tuned baseline does not train on it). "
          "The comparator at each count is the lower validation KL of the published forms and the tuned baseline; the "
          "published version replaces it only if lower by more than the one-seed noise line (4.3% on Qwen3-0.6B, 14% on Qwen3-1.7B).\n")
    print("| Model | Neurons a layer | Arm | Validation KL | Test KL | Against tuned, validation | FVU (training, last 10%) | KL weight (last 10%) |")
    print("|---|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        for count in (64, 128):
            tuned = final(name("topk", test, COUNTS[count], 42))
            tv = tuned["validation_at_k"]["kl"]
            print(f"| {model} | {count} | Tuned top-k + trained correction | {tv:.4f} | {tuned['eval_matched']['kl']:.4f} | - | - | - |")
            best = ("tuned", tv)
            for form, label in PUBLISHED:
                run = published_name(test, count, form)
                f = final(run)
                if f is None:
                    print(f"| {model} | {count} | {label} | not run | | | | |")
                    continue
                v = f["validation_at_k"]["kl"]
                fvu, w = last_metric(run, "fvu"), last_metric(run, "kl_weight")
                print(f"| {model} | {count} | {label} | {v:.4f} | {f['eval_matched']['kl']:.4f} | {100 * (v - tv) / tv:+.1f}% | "
                      f"{'-' if fvu is None else f'{fvu:.3f}'} | {'-' if w is None else f'{w:.3f}'} |")
                if v < best[1]:
                    best = (label, v)
            lower = (tv - best[1]) / tv
            reading = "tuned top-k stays the comparator" if best[0] == "tuned" else (
                f"{best[0]} is the comparator" + (" (lower by more than the noise line: seeds 0 and 1 to run)" if lower > NOISE[test][0] else
                                                  " (lower, but within the one-seed noise line)"))
            print(f"| {model} | {count} | Reading | {reading} | | | | |")
    best = {("il06", 64): "reconskip", ("il06", 128): "reconskip", ("il17", 64): "recon", ("il17", 128): "recon"}
    print("\nThree seeds of the published form that did better on seed 42, against tuned top-k on the same seed (validation KL "
          "at K). Read against the brief's three-seed noise lines (2.9% on Qwen3-0.6B, 9.4% on Qwen3-1.7B).\n")
    print("| Model | Neurons a layer | Published form | Published, by seed (42, 0, 1) | Tuned top-k, by seed | Difference, by seed | Mean difference | Reading |")
    print("|---|---|---|---|---|---|---|---|")
    for (test, count), form in best.items():
        pub = [final(published_name(test, count, form, seed=sd)) for sd in SEEDS]
        tun = [final(name("topk", test, COUNTS[count], sd)) for sd in SEEDS]
        if any(f is None for f in pub + tun):
            print(f"| {MODELS[test][0]} | {count} | {form} | not complete | | | | |")
            continue
        pv = [f["validation_at_k"]["kl"] for f in pub]; tv = [f["validation_at_k"]["kl"] for f in tun]
        d = [(a - b) / b for a, b in zip(pv, tv)]
        mean = (statistics.mean(pv) - statistics.mean(tv)) / statistics.mean(tv)
        line = NOISE[test][1]
        reading = ("published stronger (lower by more than the noise line)" if mean < -line else
                   "tuned stronger (higher by more than the noise line)" if mean > line else "level (inside the noise line)")
        label = dict(PUBLISHED)[form]
        print(f"| {MODELS[test][0]} | {count} | {label} | " + ", ".join(f"{x:.4f}" for x in pv) + " | " + ", ".join(f"{x:.4f}" for x in tv)
              + " | " + ", ".join(f"{100 * x:+.1f}%" for x in d) + f" | {100 * mean:+.1f}% | {reading} |")
    long = final(published_name("il06", 64, "reconskip", budget=4))
    tuned_long = final("il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42")
    if long is not None:
        print(f"\nAt 160,000 contexts, Qwen3-0.6B, 64 a layer: the published bypass form {long['validation_at_k']['kl']:.4f} validation, "
              f"{long['eval_matched']['kl']:.4f} test; tuned top-k {tuned_long['validation_at_k']['kl']:.4f} and "
              f"{tuned_long['eval_matched']['kl']:.4f}.")
    print()


# ----------------------------------------------------------------------------------- step 3: the references' own numbers


def references() -> None:
    print("## The public dictionaries as released (step 3)\n")
    print("Our test rows (41,000 to 43,000 of the OpenWebText token file, the first position of each context not scored). "
          "Transcoders replace every MLP at once with no error term; a feature is active when its ReLU output is above zero. "
          "Reconstruction error: each layer's FVU with that layer alone replaced, on the unmodified model's MLP input "
          "(first 64 test contexts).\n")
    print("| Model | Transcoders | Features a layer | Active features a token (all layers) | a layer, mean (lowest to highest layer) | KL | Loss increase | Top-1 agreement | Reconstruction error, mean (lowest to highest layer) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        t = jload(RUNS / f"fixedkl-transcoders-qwen3-{SHORT[test]}" / "behaviour.json")
        if t is None:
            print(f"| {model} | {TRANSCODERS[test]} | not run | | | | | | |")
            continue
        r = t["test_rows"]
        per, fvu = r["active_per_layer"], r["single_layer_fvu"]
        print(f"| {model} | {TRANSCODERS[test]} | {t['features_a_layer']:,} | {r['active']:.0f} | {statistics.mean(per):.1f} "
              f"({min(per):.1f} to {max(per):.1f}) | {r['kl']:.4f} | {r['ce_delta']:.4f} | {r['top1_agreement']:.3f} | "
              f"{statistics.mean(fvu):.3f} ({min(fvu):.3f} to {max(fvu):.3f}) |")
        tb = jload(RUNS / f"fixedkl-transcoders-qwen3-{SHORT[test]}" / "bos-behaviour.json")
        if tb is not None:
            r, per, fvu = tb["test_rows"], tb["test_rows"]["active_per_layer"], tb["test_rows"]["single_layer_fvu"]
            print(f"| {model} | the same, with <\\|endoftext\\|> before every context | {tb['features_a_layer']:,} | {r['active']:.0f} | {statistics.mean(per):.1f} "
                  f"({min(per):.1f} to {max(per):.1f}) | {r['kl']:.4f} | {r['ce_delta']:.4f} | {r['top1_agreement']:.3f} | "
                  f"{statistics.mean(fvu):.3f} ({min(fvu):.3f} to {max(fvu):.3f}) |")
    print("\nDiagnostic: KL with one layer's MLP replaced by its transcoder and the others left as they are (first 64 test "
          "contexts), `scripts/transcoder_single_layer.py`.\n")
    print("| Model | Mean over layers | Layer 0 | Layer 1 | Layer 2 | Sum over layers 3 to 27 | Highest of layers 3 to 27 |")
    print("|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        d = jload(RUNS / f"fixedkl-transcoders-qwen3-{SHORT[test]}" / "single-layer.json")
        if d is None:
            continue
        k = [x["kl"] for x in d["layers"]]
        print(f"| {model} | {statistics.mean(k):.3f} | {k[0]:.3f} | {k[1]:.3f} | {k[2]:.3f} | {sum(k[3:]):.2f} | {max(k[3:]):.3f} |")
        d = jload(RUNS / f"fixedkl-transcoders-qwen3-{SHORT[test]}" / "bos-single-layer.json")
        if d is not None:
            k = [x["kl"] for x in d["layers"]]
            print(f"| {model}, with <\\|endoftext\\|> first | {statistics.mean(k):.3f} | {k[0]:.3f} | {k[1]:.3f} | {k[2]:.3f} | {sum(k[3:]):.2f} | {max(k[3:]):.3f} |")
    s = jload(RUNS / "fixedkl-qwenscope-qwen3-1.7b-base" / "sae.json")
    print("\nQwen-Scope SAEs on Qwen3-1.7B-Base, **a reference only, across checkpoints**: they were trained on the Base "
          "checkpoint and are measured against it; each replaces the residual stream after one layer (no error term), "
          "where our arms replace every MLP of the post-trained checkpoint.\n")
    print("| SAE | Layer (depth) | Active features a token | KL | Loss increase | Top-1 agreement |")
    print("|---|---|---|---|---|---|")
    if s is None:
        print("| not run | | | | | |")
    else:
        for x in sorted(s["results"], key=lambda x: (x["k"], x["layer"])):
            print(f"| {x['repository']} | {x['layer']} ({100 * x['depth']:.0f}%) | {x['active']:.1f} | {x['kl']:.4f} | {x['ce_delta']:.4f} | {x['top1_agreement']:.3f} |")
    print()


# ----------------------------------------------------------------------------------- step 5: behaviour at equal count and equal KL


def behaviour_of(arm: str, test: str, count: int, seed: int) -> dict | None:
    return jload(RUNS / with_checkpoint(arm, test, COUNTS[count], seed) / "behaviour.json")


MEASURES = (("KL (test rows)", lambda b: b["test_rows"]["kl"], "low"),
            ("Loss increase", lambda b: b["test_rows"]["ce_delta"], "low"),
            ("Top-1 agreement", lambda b: b["test_rows"]["top1_agreement"], "high"),
            ("KL, second text", lambda b: b["second_text"]["kl"], "low"),
            ("Loss increase, second text", lambda b: b["second_text"]["ce_delta"], "low"),
            ("Top-1 agreement, second text", lambda b: b["second_text"]["top1_agreement"], "high"),
            ("ARC-Easy accuracy", lambda b: b["benchmarks"]["arc_easy"]["accuracy"], "high"),
            ("ARC-Easy agreement", lambda b: b["benchmarks"]["arc_easy"]["agreement_with_unmodified"], "high"),
            ("HellaSwag accuracy", lambda b: b["benchmarks"]["hellaswag"]["accuracy"], "high"),
            ("HellaSwag agreement", lambda b: b["benchmarks"]["hellaswag"]["agreement_with_unmodified"], "high"),
            ("MMLU accuracy", lambda b: b["benchmarks"]["mmlu"]["accuracy"], "high"),
            ("MMLU agreement", lambda b: b["benchmarks"]["mmlu"]["agreement_with_unmodified"], "high"),
            ("IOI logit difference kept", lambda b: b["mib"]["ioi"]["share_kept"], "one"),
            ("MCQA logit difference kept", lambda b: b["mib"]["mcqa"]["share_kept"], "one"),
            ("KL p50", lambda b: b["test_rows"]["kl_p50"], "low"),
            ("KL p90", lambda b: b["test_rows"]["kl_p90"], "low"),
            ("KL p99", lambda b: b["test_rows"]["kl_p99"], "low"))


def better(a: float, b: float, direction: str) -> bool:
    if direction == "low":
        return a < b
    if direction == "high":
        return a > b
    return abs(1 - a) < abs(1 - b)


def reading(method: list[float], base: list[float], direction: str) -> str:
    """Paired by seed: ahead only if ahead in every seed, behind only if behind in every seed."""
    pairs = [(m, b) for m, b in zip(method, base) if m is not None and b is not None]
    if not pairs:
        return "-"
    if all(better(m, b, direction) for m, b in pairs):
        return f"ahead ({len(pairs)})"
    if all(better(b, m, direction) for m, b in pairs):
        return f"behind ({len(pairs)})"
    return f"level ({len(pairs)})"


def unmodified_numbers(test: str) -> dict | None:
    return jload(RUNS / f"fixedkl-unmodified-qwen3-{SHORT[test]}" / "behaviour.json")


def at_equal_count() -> None:
    print("## Task behaviour at equal count (step 5)\n")
    print("Every MLP replaced at once. Mask arms keep K neurons a token on average over tokens; top-k keeps the same count at "
          "every token. Mean over the seeds with kept weights (42, 0, 1 at 64 and 128 a layer; 0 and 1 at 32 and 256). "
          "Agreement: the share of rows where the arm picks the unmodified model's answer. Logit difference kept: the mean "
          "logit difference with every MLP replaced over the unmodified model's (1 is the model's behaviour). Readings pair "
          "the seeds: ahead or behind only if so in every seed (the number of seeds in brackets).\n")
    for test, (model, _, _) in MODELS.items():
        u = unmodified_numbers(test)
        if u is not None:
            print(f"Unmodified {model}: " + ", ".join(f"{k} {v['accuracy']:.3f}" for k, v in u["benchmarks"].items()) +
                  f"; IOI logit difference {u['mib']['ioi']['logit_difference_unmodified']:.2f}, MCQA {u['mib']['mcqa']['logit_difference_unmodified']:.2f}; "
                  f"second text loss {u['second_text']['ce_clean']:.3f} nats.\n")
        print(f"### {model}\n")
        print("| Measure | Neurons a layer | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |")
        print("|---|---|---|---|---|---|---|")
        for label, get, direction in MEASURES:
            for count in COUNTS:
                vals = {arm: [None if (b := behaviour_of(arm, test, count, s)) is None else get(b) for s in SEEDS] for arm in ("topk", "cutoff", "form")}
                if all(v is None for vs in vals.values() for v in vs):
                    continue
                means = {arm: [v for v in vs if v is not None] for arm, vs in vals.items()}
                cells = [f"{statistics.mean(v):.4f}" if v else "-" for v in means.values()]
                print(f"| {label} | {count} | " + " | ".join(cells) + f" | {reading(vals['form'], vals['topk'], direction)} | "
                      f"{reading(vals['form'], vals['cutoff'], direction)} |")
        print()


def interpolate_measure(arm: str, test: str, seed: int, target: float, get) -> float | None:
    """The measure at the count where this seed's KL curve (test KL of the runs) reaches ``target``, linear in the log
    of the count between the two counts either side; None when either side has no behaviour file or the target is
    outside the counts run for this seed."""
    pts = [(c, kl(arm, test, k, seed)) for c, k in COUNTS.items()]
    pts = [p for p in pts if p[1] is not None]
    for (c0, k0), (c1, k1) in zip(pts, pts[1:]):
        if k1 <= target <= k0:
            b0, b1 = behaviour_of(arm, test, c0, seed), behaviour_of(arm, test, c1, seed)
            if b0 is None or b1 is None:
                return None
            x = (k0 - target) / (k0 - k1) if k0 != k1 else 0.0
            return get(b0) + (get(b1) - get(b0)) * x
    return None


def at_equal_kl() -> None:
    print("## Task behaviour at equal KL (step 5)\n")
    print("Each arm at the count where its test KL reaches the target (tuned top-k's three-seed test mean at 64 or 128 a layer), "
          "every measure interpolated linearly in the logarithm of the count between the two counts either side, seed by seed. "
          "Mask arms keep K neurons a token on average over tokens. A seed enters a cell only when it has kept weights at both "
          "counts either side (seed 42 only between 64 and 128). Readings pair the seeds.\n")
    for test, (model, _, _) in MODELS.items():
        print(f"### {model}\n")
        print("| Measure | Target | Top-k + correction | Cut-off + correction | The method | Method against top-k | Method against cut-off |")
        print("|---|---|---|---|---|---|---|")
        for label, get, direction in MEASURES[1:]:
            for tlabel, target in targets(test)[:2]:
                vals = {arm: [interpolate_measure(arm, test, s, target, get) for s in SEEDS] for arm in ("topk", "cutoff", "form")}
                if all(v is None for vs in vals.values() for v in vs):
                    continue
                cells = [f"{statistics.mean([v for v in vs if v is not None]):.4f}" if any(v is not None for v in vs) else "-" for vs in vals.values()]
                print(f"| {label} | {target:.4f} ({tlabel.split(' at ')[-1]}) | " + " | ".join(cells) + f" | {reading(vals['form'], vals['topk'], direction)} | "
                      f"{reading(vals['form'], vals['cutoff'], direction)} |")
        print()


def per_token() -> None:
    print("## Per-token KL and agreement by the count a token received (step 5)\n")
    print("Test rows, every scored token. The count is the token's number of kept neurons summed over the 28 layers; tokens are "
          "ranked by it and cut into ten equal groups (ties broken at random). Top-k gives every token the same count and has "
          "one group. Mean over the seeds with kept weights.\n")
    print("| Model | Neurons a layer | Arm | Decile of the count | Count a token (mean) | KL p50 | KL p90 | KL p99 | Top-1 agreement |")
    print("|---|---|---|---|---|---|---|---|---|")
    for test, (model, _, _) in MODELS.items():
        for count in (64, 128):
            for arm, label in ARMS3:
                bs = [b for s in SEEDS if (b := behaviour_of(arm, test, count, s)) is not None]
                if not bs:
                    continue
                m = lambda key: statistics.mean(b["test_rows"][key] for b in bs)
                print(f"| {model} | {count} | {label} | all | {m('active'):.0f} | {m('kl_p50'):.4f} | {m('kl_p90'):.4f} | {m('kl_p99'):.4f} | {m('top1_agreement'):.3f} |")
                if bs[0]["test_rows"].get("deciles"):
                    for d in range(10):
                        md = lambda key: statistics.mean(b["test_rows"]["deciles"][d][key] for b in bs)
                        print(f"| | | | {d + 1} | {md('count_mean'):.0f} | {md('kl_p50'):.4f} | {md('kl_p90'):.4f} | {md('kl_p99'):.4f} | {md('top1_agreement'):.3f} |")
    print()


def probing_at_1e4() -> None:
    print("## Sparse probing of the method with the correction at 1e-4 (Qwen3-1.7B, 64 a layer)\n")
    print("Same settings as the earlier probing (113 datasets, all MLP neurons at the last token, k units by class-mean gap, L1 "
          "logistic regression, test AUC). Mask arms keep K neurons a token on average. The method at 1e-4 is the brief's "
          "frozen rate; the reported Qwen3-1.7B arm used 3e-5, chosen on validation KL.\n")
    arms = (("The method, correction at 1e-4", lambda s: f"il17-joint-cut-bw0.5-thr0.005-fresh-b1{'-ck' if s == 42 else ''}-K1792-s{s}"),
            ("The method, correction at 3e-5 (as reported)", lambda s: with_checkpoint("form", "il17", 1792, s)),
            ("Top-k + correction", lambda s: with_checkpoint("topk", "il17", 1792, s)),
            ("Cut-off + correction", lambda s: with_checkpoint("cutoff", "il17", 1792, s)))
    print("| Arm | Seed | Test KL | k = 1 | k = 5 | k = 16 |")
    print("|---|---|---|---|---|---|")
    got = {}
    for label, run in arms:
        for seed in SEEDS:
            p, f = jload(RUNS / run(seed) / "probing.json"), final(run(seed))
            if p is None:
                print(f"| {label} | {seed} | not run | | | |")
                continue
            a = p["mean_test_auc"]
            got[label, seed] = a
            print(f"| {label} | {seed} | {f['eval_matched']['kl']:.4f} | {a['1']:.4f} | {a['5']:.4f} | {a['16']:.4f} |")
    print("\n| k | 1e-4 method less top-k, by seed | Reading | 1e-4 method less the cut-off, by seed | Reading | 1e-4 method less the 3e-5 method, by seed | Reading |")
    print("|---|---|---|---|---|---|---|")
    m = "The method, correction at 1e-4"
    for k in ("1", "5", "16"):
        cells = []
        for other in ("Top-k + correction", "Cut-off + correction", "The method, correction at 3e-5 (as reported)"):
            d = [got[m, s][k] - got[other, s][k] for s in SEEDS if (m, s) in got and (other, s) in got]
            reading = ("ahead" if d and all(x > 0 for x in d) else "behind" if d and all(x < 0 for x in d) else "level") + f" ({len(d)})"
            cells += [", ".join(f"{x:+.4f}" for x in d), reading]
        print(f"| {k} | " + " | ".join(cells) + " |")
    print()


PILOTS = (("il06", 64, 0.4277), ("il06", 128, 0.3339), ("il17", 64, 0.5480), ("il17", 128, 0.4049))


def pilot() -> None:
    print("## The constraint turned round: minimise the count subject to KL at or under a target (step 6)\n")
    print("The frozen form with no count target: each kept neuron costs a price per token that a multiplier raises while the "
          "running average of the batch KL (momentum 0.95) is under the target and lowers while over (attempt 1's controller; "
          "thresholds start at the comparator's count). Target: the comparator's validation KL at that count. Scored at the "
          "gate it trains with. Pass: validation KL within 2% of the target and the count within 10% of step 2's interpolated "
          "count (the three-seed test curve at the target). The count is on average over tokens.\n")
    print("| Model | Target (comparator at) | Seed | Validation KL | Against the target | Neurons a layer (validation) | Step 2's count | Against it | Pass | Test KL | Neurons a layer (test) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for test, count, target in PILOTS:
        c2 = needed(curve("form", test, None), target)
        for seed in SEEDS:
            run = f"{test}-fixedkl-pilot-a1-t{target:.4f}-K{COUNTS[count]}-s{seed}"
            f = final(run)
            model = MODELS[test][0]
            if f is None:
                continue
            v = f["validation_at_k"]
            a = v["active"] / 28
            ok = abs(v["kl"] - target) <= 0.02 * target and abs(a - c2) <= 0.1 * c2
            print(f"| {model} | {target:.4f} ({count} a layer) | {seed} | {v['kl']:.4f} | {100 * (v['kl'] - target) / target:+.1f}% | {a:.1f} | "
                  f"{c2:.1f} | {100 * (a - c2) / c2:+.1f}% | {'yes' if ok else 'no'} | {f['eval']['kl']:.4f} | {f['eval']['active'] / 28:.1f} |")
    print()


if __name__ == "__main__":
    fixed_kl()
    published()
    references()
    at_equal_count()
    at_equal_kl()
    per_token()
    probing_at_1e4()
    pilot()
