"""Stage B of the plan of 23 Nov: benchmark accuracy and free generation with a mask applied.

    python scripts/stage_b_tasks.py --unmasked Qwen/Qwen2.5-0.5B --out runs/stB-unmasked-qwen05/tasks.json
    python scripts/stage_b_tasks.py runs/nq-M-dual-K5832-s42 ...                      (a learned mask: tasks.json in each run)
    python scripts/stage_b_tasks.py runs/nq-L-pct-K35016-s42 --match runs/nq-M-dual-lr0.01-K35016-s42
    add --quick for a few examples a task (a full-size check before the real scoring), --no-generation to skip the text

Tasks (fixed in plans/archive/2026-11-24-one-run.md on 24 Nov): openbookqa, arc_easy, arc_challenge, winogrande, hellaswag,
piqa, boolq, sciq, mmlu; zero-shot, the first 500 examples of each (MMLU: 9 a subject, 513 in all), metric ``acc``,
through lm-eval 0.4.13 with the masked model as its model class (``lsae.evaluation.tasks.masked_lm``).

A mask is applied as it was scored: a threshold mask at the common scale its matched scoring solved. Its thresholds
are fixed, so the number of neurons it keeps on task text differs from K: the realised count is recorded per task.
``--match`` scores a baseline at the realised count of the named run on each task: a threshold mask's scale is solved
on that task's own sequences, a top-k mask's per-layer k is scaled to it.

Generation: 200 prompts (the first 32 tokens of the run's first 200 test contexts), 256 new tokens each, sampled at
temperature 1 with seed 0; scored by the unmasked model's loss on the new tokens and the rate of repeated 4-grams.
"""

import argparse
import json
import traceback
from pathlib import Path

import numpy as np
import torch

from lsae.data.fused import forward
from lsae.evaluation import tasks
from lsae.run import load_model, load_run

TASKS = ("openbookqa", "arc_easy", "arc_challenge", "winogrande", "hellaswag", "piqa", "boolq", "sciq", "mmlu")
LIMIT = {task: 500 for task in TASKS} | {"mmlu": 9}
CHANCE = {task: 0.25 for task in TASKS} | {"winogrande": 0.5, "piqa": 0.5, "boolq": 0.5}
PROMPTS, PROMPT_TOKENS, NEW_TOKENS = 200, 32, 256


def accuracy(result: dict, task: str) -> float:
    row = result["results"][task]
    return float(row["acc,none"] if "acc,none" in row else row["acc"])


def scale_topk(mask, target: float) -> None:
    """A top-k mask at ``target`` neurons a token: its per-layer k scaled in proportion and rounded."""
    if mask.cfg.mask.kind == "topk_greedy":
        k = mask.greedy_k.double()
        mask.greedy_k.copy_((k * target / k.sum()).round().clamp_min(1).to(mask.greedy_k.dtype))
    else:
        k = np.array(mask.cfg.mask.k, dtype=float)
        mask.cfg.mask.k[:] = [max(1, int(round(v))) for v in k * target / k.sum()]


def solve_on(mask, logits_fn, sequences, target: float, batch: int, pad: int, device, max_length: int) -> float:
    """The common scale at which a threshold mask keeps ``target`` neurons a token on ``sequences``."""
    def active(scale: float) -> float:
        mask.gate_scale = scale
        return tasks.score_continuations(logits_fn, sequences, batch, pad, device, max_length)["active"]

    low, high = mask.gate_scale, mask.gate_scale
    while active(low) <= target and low > 1e-4:
        low /= 2
    while active(high) > target and high < 1e4:
        high *= 2
    scale = high
    for _ in range(30):
        scale = (low * high) ** 0.5
        count = active(scale)
        if abs(count - target) <= 0.002 * target:
            break
        low, high = (scale, high) if count > target else (low, scale)
    mask.gate_scale = scale
    return scale


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--unmasked")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--match", type=Path, help="a run whose realised count on each task this baseline is scored at")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-generation", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    import lm_eval

    jobs = [(None, args.out)] if args.unmasked else [(run, run / "tasks.json") for run in args.runs]
    models, failed = {}, []
    for run, out_path in jobs:
        try:
            if run is None:
                model = models.setdefault(args.unmasked, load_model(args.unmasked, args.device))
                mask, cfg, store, name = None, None, None, args.unmasked
            else:
                import yaml
                raw = yaml.safe_load((run / "config.yaml").read_text())
                model = models.setdefault(raw["model"]["name"], load_model(raw["model"]["name"], args.device))
                cfg, store, model, mask = load_run(run, model)
                final = json.loads((run / "final.json").read_text())
                mask.gate_scale = final.get("eval_matched", {}).get("gate_scale", 1.0)
                name = raw["model"]["name"]
            tokenizer = model.tokenizer
            pad = tokenizer.eos_token_id
            max_length = min(model.cfg.n_ctx, 1024)

            def original(batch):
                return forward(model, batch).logits, None

            def masked(batch):
                logits, counts = mask.masked_logits(batch)
                return logits, counts.sum(-1)

            logits_fn = original if mask is None else masked
            reference = json.loads((args.match / "tasks.json").read_text()) if args.match else None
            out = {"run": run.name if run else f"unmasked {name}", "model": name, "quick": args.quick, "tasks": {},
                   "matched_to": args.match.name if args.match else None}
            base_scale = mask.gate_scale if mask is not None else None
            base_k = None if mask is None or mask.cfg.mask.kind == "threshold" else (
                mask.greedy_k.clone() if mask.cfg.mask.kind == "topk_greedy" else list(mask.cfg.mask.k))
            for task in TASKS:
                limit = 4 if args.quick else LIMIT[task]
                captured = []
                lm = tasks.masked_lm(logits_fn, tokenizer, args.batch, pad, args.device, max_length)
                if reference is not None:      # a first pass only to see the task's sequences, then the count is matched
                    inner = lm.loglikelihood

                    def capture(requests, inner=inner):
                        for request in requests:
                            context, continuation = request.args
                            captured.append((lm._encode(context) if context else [pad], lm._encode(continuation)))
                        return inner(requests)
                    lm.loglikelihood = capture
                    lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=0, limit=limit, bootstrap_iters=0)
                    target = reference["tasks"][task]["active"]
                    if mask.cfg.mask.kind == "threshold":
                        mask.gate_scale = base_scale
                        solve_on(mask, masked, captured[:400], target, args.batch, pad, args.device, max_length)
                    else:
                        if mask.cfg.mask.kind == "topk_greedy":
                            mask.greedy_k.copy_(base_k)
                        else:
                            mask.cfg.mask.k[:] = base_k
                        scale_topk(mask, target)
                    lm = tasks.masked_lm(logits_fn, tokenizer, args.batch, pad, args.device, max_length)
                result = lm_eval.simple_evaluate(model=lm, tasks=[task], num_fewshot=0, limit=limit, bootstrap_iters=0)
                row = {"acc": accuracy(result, task), "chance": CHANCE[task]}
                if lm.usage["tokens"]:
                    row.update({"active": lm.usage["kept"] / lm.usage["tokens"], "tokens": lm.usage["tokens"]})
                if mask is not None and mask.cfg.mask.kind == "threshold":
                    row["gate_scale"] = mask.gate_scale
                out["tasks"][task] = row
                print(f"{out['run']} {task}: acc {row['acc']:.3f}" + (f" active {row['active']:.0f}" if "active" in row else ""), flush=True)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(out, indent=1) + "\n")
            if mask is not None:
                mask.gate_scale = base_scale
            if not args.no_generation and store is not None:
                rows = store.rows(cfg.data.test)[:8 if args.quick else PROMPTS, :PROMPT_TOKENS]
                prompts = torch.from_numpy(np.array(rows, dtype=np.int64))
                out["generation"] = tasks.generate_and_score(logits_fn, original, prompts, 8 if args.quick else NEW_TOKENS,
                                                             batch=50, seed=0, device=args.device)
            out_path.write_text(json.dumps(out, indent=1) + "\n")
            print(f"{out['run']}: written", flush=True)
        except Exception:  # noqa: BLE001 - one run's failure must not cost the others
            failed.append(str(run or args.unmasked))
            print(f"{run or args.unmasked}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
