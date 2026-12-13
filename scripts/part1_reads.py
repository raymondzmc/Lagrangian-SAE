"""Part 1's reads on frozen masks (plans/archive/2026-11-24-one-run.md, wave 1), all written to one file:

    python scripts/part1_reads.py --out runs/nq-M-dual-inst-K35016-s42/part1_reads.json [--quick]

- the one-step test from four starts: Qwen2.5-0.5B 30% (the starting mask and the rate-0.01 mask), Qwen2.5-0.5B 5%
  and GPT-2 small 30% (their starting masks);
- which tokens carry the KL, on the rate-0.1 and rate-0.01 masks at Qwen2.5-0.5B 30%;
- where the damage sits: the rate-0.1 mask with one layer's thresholds, the per-layer shares, or the pattern within
  layers taken from the rate-0.01 mask;
- the average of the rate-0.1 run's snapshots over its high-rate phase (steps 500 to 2,500), scored as one mask;
- from the instrumented run, if it is there: reversals, net movement over the path, and the agreement of the
  gradient's sign between two halves of a batch.
``--quick`` runs every part at a token size, to find faults at full model size before the real job.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from lsae.build import build_objective
from lsae.evaluation.mask import mask_budget
from lsae.experiments import drift
from lsae.run import load_run

K30 = "K35016-s42"
FAST, SLOW, INST = f"nq-M-dual-snap-{K30}", f"nq-M-dual-lr0.01-{K30}", f"nq-M-dual-inst-{K30}"
# (label, run, snapshot step or None for the final checkpoint, the multiplier the step is taken at). A starting mask's
# own multiplier is 0 (training has not begun); the step is taken at the value training had reached by step 100
# (the mean of steps 95 to 105 in that run's log), and at 0 beside it for the cell R1 reads.
STARTS = (("qwen 30%, start", FAST, 0, 0.3807), ("qwen 30%, start, multiplier 0", FAST, 0, 0.0),
          ("qwen 30%, rate-0.01 mask", SLOW, None, None),
          ("qwen 5%, start", "nq-M-dual-snap-K5832-s42", 0, 1.2033), ("gpt2 30%, start", "ng-M-dual-snap-K11064-s42", 0, 0.2343))


def loaded(runs: Path, name: str, step: int | None, models: dict):
    """A run's config, rows and mask, at a snapshot or at its final checkpoint, with the multiplier it had there."""
    cfg, store, model, mask = load_run(runs / name, models.get(name.split("-")[0]))
    models[name.split("-")[0]] = model
    objective = build_objective(cfg.objective)
    if step is not None:
        snap = drift._load_snapshot(mask, runs / name / "snapshots" / f"step-{step:06d}.pt")
        objective.load_state(snap["objective"])
    else:
        mask.use_averaged = False
        final = json.loads((runs / name / "final.json").read_text())
        for term in objective.terms:
            term.controller.value = final["objective"][term.count]["final"]
    first = 1 if cfg.data.drop_first_position else 0
    return cfg, store, model, mask, objective, first


def half_agreement(mask, objective, rows, batch: int) -> float:
    """The share of thresholds whose gradient has the same sign on the two halves of a batch (both non-zero), over batches."""
    same = total = 0
    for tokens in drift._batches(rows, batch, drift._device(mask)):
        a = drift._threshold_grad(mask, tokens[:batch // 2], objective)
        b = drift._threshold_grad(mask, tokens[batch // 2:], objective)
        both = (a != 0) & (b != 0)
        same += int(((a * b) > 0)[both].sum())
        total += int(both.sum())
    return same / max(1, total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--starts", help="one-step starts to run, as a ;-separated list of their labels (default: all)")
    parser.add_argument("--batches", type=int, help="measured batches of the real step (default 20)")
    parser.add_argument("--groups", type=int, help="groups of the averaged and raw steps (default 4)")
    parser.add_argument("--only-one-step", action="store_true", help="stop after the one-step test")
    parser.add_argument("--base", type=Path, help="an earlier output whose one-step results are kept and added to")
    args = parser.parse_args()
    q = args.quick
    sizes = {"solve": 16, "score": 16} if q else {"solve": 48, "score": 96}
    step = dict(warm=2, batches=2, averaged=2, rates=(0.1,), raw_moves=(0.01,), gap=1, groups=2) if q else {}
    shape = dict(warm=100, batches=20, averaged=200, gap=20, groups=4) | {k: v for k, v in step.items() if k in ("warm", "batches", "averaged", "gap", "groups")}
    out, models = {"quick": q, "sizes": sizes}, {}
    if args.batches:
        step["batches"] = shape["batches"] = args.batches
    if args.groups:
        step["groups"] = shape["groups"] = args.groups

    out["one_step"] = json.loads(args.base.read_text())["one_step"] if args.base else {}
    wanted = args.starts.split(";") if args.starts else [label for label, *_ in STARTS]
    for label, name, at, multiplier in STARTS:
        if label not in wanted:
            continue
        cfg, store, model, mask, objective, first = loaded(args.runs, name, at, models)
        if multiplier is not None:
            for term in objective.terms:
                term.controller.value = multiplier
        b = cfg.data.batch_contexts
        val = store.rows(cfg.data.val)
        need = (shape["warm"] + shape["batches"] * (shape["gap"] + 1) + shape["groups"] * shape["averaged"]) * b
        r = drift.one_step(model, mask, objective, store.rows(cfg.data.train)[:need], val[:sizes["solve"]],
                           val[sizes["solve"]:sizes["solve"] + sizes["score"]], b, first, mask_budget(cfg),
                           betas=tuple(cfg.optim.betas), eps=cfg.optim.eps, **step)
        out["one_step"][label] = {"run": name, "step": at, "multiplier": objective.terms[0].controller.value, **r}
        print(f"one-step {label}: base {r['base_kl']:.4f} " + " ".join(f"{x['rate']:g}:{x['mean']:+.4f}" for x in r["real"]), flush=True)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.with_suffix(".partial.json").write_text(json.dumps(out, indent=1))

    if args.only_one_step:
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        print(f"written {args.out}", flush=True)
        return
    cfg, store, model, mask, objective, first = loaded(args.runs, FAST, 5000, models)
    b, target, val = cfg.eval.batch_contexts, mask_budget(cfg), store.rows(cfg.data.val)
    solve, score = val[:sizes["solve"]], val[sizes["solve"]:sizes["solve"] + (16 if q else 200)]
    fast = mask.threshold.detach().clone()
    slow = torch.load(args.runs / SLOW / "checkpoint.pt", map_location=fast.device, weights_only=True)["trainable"]["threshold"]
    out["which_tokens"] = {"rate 0.1": drift.which_tokens(model, mask, solve, score, b, first, target)}
    out["damage"] = {"by_layer": drift.layer_damage(model, mask, slow, solve, score, b, first, target) if not q else None,
                     "budgets_or_choice": drift.budgets_or_choice(model, mask, slow, solve, score, b, first, target)}
    with torch.no_grad():
        mask.threshold.copy_(slow)
    out["which_tokens"]["rate 0.01"] = drift.which_tokens(model, mask, solve, score, b, first, target)
    steps = (500, 1000) if q else tuple(range(500, 2501, 250))
    out["averaging"] = drift.averaged_snapshots(args.runs / FAST, model, steps=steps, sizes=sizes)
    # the rate-0.01 mask on the averaging read's own rows: R2 compares the averaged mask with it
    reference = drift.matched(model, mask, val[:sizes["solve"]], val[sizes["solve"]:sizes["solve"] + sizes["score"]], b, first, target)
    out["averaging"]["rate_0.01_mask_same_rows"] = {"kl": reference["kl"], "active": reference["active"]}
    print("which tokens, damage, averaging: done", flush=True)

    try:
        instrumented(args, out, models, q)
    except Exception as error:  # noqa: BLE001 - the reads above must not be lost to a fault here
        out["instrumented_error"] = repr(error)
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"written {args.out}", flush=True)


def instrumented(args, out: dict, models: dict, q: bool) -> None:
    if (args.runs / INST / "snapshots").exists():
        cfg, store, model, mask, objective, first = loaded(args.runs, INST, 0, models)
        snaps = sorted((args.runs / INST / "snapshots").glob("step-*.pt"))
        states = [torch.load(p, map_location="cpu", weights_only=True) for p in snaps]
        rows = store.rows(cfg.data.val)[600:600 + (16 if q else 64)]
        inst = []
        for index, (previous, state) in enumerate(zip(states, states[1:])):
            window = {key: state["trainable"][key] - previous["trainable"][key] for key in ("path_length", "reversals")}
            window["threshold"] = state["trainable"]["threshold"]
            entry = {"from": previous["step"], "to": state["step"],
                     **drift.movement(previous["trainable"], window, state["step"] - previous["step"])}
            if state["step"] in (states[1]["step"], 1500, states[-1]["step"]):
                snap = drift._load_snapshot(mask, snaps[index + 1])
                objective.load_state(snap["objective"])
                entry["half_batch_sign_agreement"] = half_agreement(mask, objective, rows, cfg.data.batch_contexts)
                entry["half_batch_sign_agreement_kl_only"] = half_agreement(mask, None, rows, cfg.data.batch_contexts)
            inst.append(entry)
        out["instrumented"] = inst


if __name__ == "__main__":
    main()
