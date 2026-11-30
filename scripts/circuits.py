"""Circuit faithfulness against size on MIB's tasks with circuits of MLP hidden neurons (``lsae.experiments.circuits``):

    python scripts/circuits.py --model Qwen/Qwen2.5-0.5B --tasks ioi mcqa --split test --out runs/circuits-qwen2.5-0.5b runs/<trained mask run> ...
    add --quick for 20 training and 20 scoring examples of each task (a full-size check before the real job)

For each task: rankings of the model's MLP neurons are made on MIB's training rows only (1,000 of IOI's, all of
MCQA's), then each ranking's faithfulness curve, CPR and CMD are measured on the split asked for. Rankings: how often
each trained mask keeps a neuron on the task's clean prompts (ties by the activation gap); attribution patching on the
MLP neurons, with the gradient at the clean pass and with integrated gradients; the mean activation gap between the
clean and the counterfactual prompt; random orders. As in MIB, CPR is read from the ranking by signed score and CMD
from the ranking by absolute score. One JSON per task in ``--out``.
"""

import argparse
import json
import time
import traceback
from pathlib import Path

import torch

from lsae.evaluation.mask import mask_budget, solve_mask_scale
from lsae.experiments import circuits as C
from lsae.run import load_model, load_run
from lsae.training.runlog import environment

BATCH = 10      # MIB's replicate.sh for Qwen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", nargs="+", default=["ioi", "mcqa"], choices=sorted(C.TASKS))
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--random-seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--ig-steps", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = args.device
    model = load_model(args.model, device)
    layers, neurons = model.cfg.n_layers, model.blocks[0].mlp.W_in.shape[1]
    masks = {}
    for run in args.runs:
        cfg, store, _, mask = load_run(run, model)
        if cfg.model.name != args.model:
            raise SystemExit(f"{run.name} is a run of {cfg.model.name}, not {args.model}")
        first = 1 if cfg.data.drop_first_position else 0
        with torch.no_grad():
            mask.gate_scale = solve_mask_scale(model, mask, store.rows(cfg.data.val)[:cfg.eval.matched.contexts], cfg.eval.batch_contexts,
                                               first, mask_budget(cfg))["gate_scale"]
        masks[run.name] = (mask, first)
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for task in args.tasks:
        try:
            started = time.time()
            limit = 20 if args.quick else None
            train_rows = C.load_examples(task, "train", model.tokenizer, 20 if args.quick else C.TRAIN_EXAMPLES[task])
            score_rows = C.load_examples(task, args.split, model.tokenizer, limit)
            train, score = C.batches(model, train_rows, BATCH, device), C.batches(model, score_rows, BATCH, device)
            with torch.no_grad():
                gap = C.activation_gap(model, train, layers, device)
            scores = {"activation gap": (gap, None)}
            scores["attribution"] = (C.attribution(model, train, layers, device), None)
            scores[f"attribution, integrated gradients ({args.ig_steps} steps)"] = (C.attribution(model, train, layers, device, steps=args.ig_steps), None)
            for name, (mask, first) in masks.items():
                scores[f"kept by {name}"] = (C.keep_frequency(mask, train, device, first), gap)
            rankings = {}
            for name, (s, tie) in scores.items():
                signed = C.faithfulness_curve(model, score, C.order_of(s, tie), layers, neurons, device)
                if bool((s < 0).any()):
                    absolute = C.faithfulness_curve(model, score, C.order_of(s.abs(), tie), layers, neurons, device)
                else:
                    absolute = signed
                rankings[name] = {"cpr": signed["cpr"], "cmd": absolute["cmd"], "by_signed_score": signed, "by_absolute_score": absolute,
                                  "neurons_with_a_nonzero_score": int((s != 0).sum())}
                print(f"{task} {name}: CPR {signed['cpr']:.3f} CMD {absolute['cmd']:.3f}", flush=True)
            for seed in args.random_seeds:
                curve = C.faithfulness_curve(model, score, C.random_order(layers * neurons, seed), layers, neurons, device)
                rankings[f"random (seed {seed})"] = {"cpr": curve["cpr"], "cmd": curve["cmd"], "by_signed_score": curve, "by_absolute_score": curve}
                print(f"{task} random {seed}: CPR {curve['cpr']:.3f} CMD {curve['cmd']:.3f}", flush=True)
            result = {"task": task, "model": args.model, "split": args.split, "quick": args.quick, "layers": layers, "neurons_a_layer": neurons,
                      "train_examples": sum(b[0].shape[0] for b in train), "train_examples_left_out_for_length": C.skipped(train_rows, model),
                      "score_examples": sum(b[0].shape[0] for b in score), "score_examples_left_out_for_length": C.skipped(score_rows, model),
                      "percentages": list(C.PERCENTAGES), "rankings": rankings, "seconds": time.time() - started,
                      "environment": environment(device)}
            name = f"{'quick-' if args.quick else ''}{task}-{args.split}.json"
            (args.out / name).write_text(json.dumps(result) + "\n")
            print(f"{task}: written {args.out / name} in {result['seconds']:.0f} s", flush=True)
        except Exception:  # noqa: BLE001 - one task's failure must not cost the other
            failed.append(task)
            print(f"{task}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
