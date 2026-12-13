"""Item 5 of the plan of 25 Nov (plans/archive/2026-11-25-before-b-and-c.md):

    python scripts/noise_reads.py inst runs/nq-M-dual-inst-K5832-s42 runs/ng-M-dual-inst-K11064-s42   -> noise.json in each
    python scripts/noise_reads.py band --out runs/nq-M-dual-snap-K35016-s42/band_occupancy.json       -> one file
    add --quick to run at a token size (a full-size check before the real job)

``inst``: from an instrumented run's snapshots, per window, how often a threshold's update reversed and its net
movement over its path; and the half-batch sign agreement of the gradient at the first snapshot after the start, at
30% of training and at the end (Part 1's read, on any cell). ``band``: per threshold, the scored tokens inside the
kernel's band, as the number expected in one training step, at the checkpoints of ``BAND``.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import part1_reads as p1  # noqa: E402

from lsae.experiments import drift  # noqa: E402

Q30, Q5, G30 = "nq-M-dual-snap-K35016-s42", "nq-M-dual-snap-K5832-s42", "ng-M-dual-snap-K11064-s42"
# (label, run, snapshot step or None for the final checkpoint)
BAND = (("qwen 30%, start", Q30, 0), ("qwen 30%, rate 0.1, worst (step 1,500)", Q30, 1500), ("qwen 30%, rate 0.1, end", Q30, 5000),
        ("qwen 30%, rate-0.01 mask", "nq-M-dual-lr0.01-K35016-s42", None),
        ("qwen 5%, start", Q5, 0), ("qwen 5%, rate 0.1, 30% of training", Q5, 1500), ("qwen 5%, rate 0.1, end", Q5, 5000),
        ("gpt2 30%, start", G30, 0), ("gpt2 30%, rate 0.1, 30% of training", G30, 750), ("gpt2 30%, rate 0.1, end", G30, 2500))


def instrumented(run: Path, models: dict, quick: bool) -> list[dict]:
    cfg, store, model, mask, objective, first = p1.loaded(run.parent, run.name, 0, models)
    snaps = sorted((run / "snapshots").glob("step-*.pt"))
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in snaps]
    rows = store.rows(cfg.data.val)[600:600 + (16 if quick else 64)]
    marks = {1, round(0.3 * (len(states) - 1)), len(states) - 1}
    out = []
    for index, (previous, state) in enumerate(zip(states, states[1:]), start=1):
        window = {key: state["trainable"][key] - previous["trainable"][key] for key in ("path_length", "reversals")}
        window["threshold"] = state["trainable"]["threshold"]
        entry = {"from": previous["step"], "to": state["step"],
                 **drift.movement(previous["trainable"], window, state["step"] - previous["step"])}
        if index in marks:
            snap = drift._load_snapshot(mask, snaps[index])
            objective.load_state(snap["objective"])
            entry["half_batch_sign_agreement"] = p1.half_agreement(mask, objective, rows, cfg.data.batch_contexts)
            entry["half_batch_sign_agreement_kl_only"] = p1.half_agreement(mask, None, rows, cfg.data.batch_contexts)
        out.append(entry)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["inst", "band"])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    models = {}
    if args.kind == "inst":
        for run in args.runs:
            windows = instrumented(run, models, args.quick)
            (run / (("quick-" if args.quick else "") + "noise.json")).write_text(json.dumps({"run": run.name, "quick": args.quick, "windows": windows}, indent=1) + "\n")
            print(f"inst {run.name}: written", flush=True)
        return
    out = {"quick": args.quick, "points": []}
    for label, name, step in (BAND[:2] if args.quick else BAND):
        cfg, store, model, mask, _, first = p1.loaded(Path("runs"), name, step, models)
        rows = store.rows(cfg.data.val)[600:600 + (16 if args.quick else 64)]
        b = cfg.data.batch_contexts
        r = drift.band_occupancy(model, mask, rows, cfg.eval.batch_contexts, first, step_tokens=b * (rows.shape[1] - first))
        out["points"].append({"label": label, "run": name, "step": step, "bandwidth": cfg.trainable.mask.bandwidth, **r})
        print(f"band {label}: under one a step {r['share_under_one_a_step']:.3f}, none {r['share_none']:.3f}, median {r['median_a_step']:.1f}", flush=True)
        args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"written {args.out}", flush=True)


if __name__ == "__main__":
    main()
