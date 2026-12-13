"""Stage A's reads on finished mask runs (plan of 23 Nov, Part 2; plans/archive/2026-11-24-one-run.md):

    python scripts/stage_a_reads.py swap  runs/nq-M-dual-K5832-s42 ...      -> swap_sets.json in each run
    python scripts/stage_a_reads.py apart runs/nq-topk-uniform+rcorr-K5832-s42 ...   -> correction_apart.json
    python scripts/stage_a_reads.py role  runs/<any mask run> ... [--contexts 100]   -> role_transfer.json
    python scripts/stage_a_reads.py replaced runs/nq-topk-uniform+remix-K5832-s42 ...  -> correction_replaced.json
    add --quick to run each at a token size (a full-size check before the real job)

Every mask is read at its budget: a threshold mask's common scale is solved on the first validation rows the matched
scoring uses; the reads then use validation rows after those. ``swap`` compares with per-layer top-k at K / layers
and adds the rank correlation of the thresholds with each neuron's mean attribution. ``role`` uses 1,000 neurons on
16 contexts (the plan of 23 Nov names 100 contexts; 16 keeps the read to minutes a run, a deviation named in the report).
"""

import argparse
import json
import traceback
from pathlib import Path

import torch
import yaml

from lsae.evaluation.mask import mask_budget, solve_mask_scale
from lsae.experiments import drift, neurons
from lsae.experiments import usefulness as U
from lsae.run import load_model, load_run

FILES = {"swap": "swap_sets.json", "apart": "correction_apart.json", "role": "role_transfer.json", "replaced": "correction_replaced.json",
         "directions": "correction_directions.json"}   # the same read under item 3's replacement of 25 Nov, with the rank-r variants


def attribution_agreement(mask, rows, batch: int, first: int) -> float:
    """Spearman, over neurons, of the threshold against the neuron's mean attribution (a high threshold should go
    with a low attribution, so a negative number is agreement)."""
    total = torch.zeros_like(mask.threshold, dtype=torch.float64)
    for tokens in drift._batches(rows, batch, drift._device(mask)):
        total += mask._attribution(tokens)[:, first:-1].flatten(0, 1).double().sum(0)
    return drift._spearman(mask.threshold.detach().flatten().cpu().numpy(), total.flatten().cpu().numpy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=sorted(FILES))
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--contexts", type=int, default=16, help="role: validation contexts a neuron is read on (plan of 23 Nov: 100)")
    parser.add_argument("--neurons", type=int, default=1000, help="role: neurons drawn")
    args = parser.parse_args()
    models, failed = {}, []
    for run in args.runs:
        try:
            raw = yaml.safe_load((run / "config.yaml").read_text())
            name = raw["model"]["name"]
            if name not in models:
                models[name] = load_model(name, raw["run"]["device"])
            cfg, store, model, mask = load_run(run, models[name])
            first = 1 if cfg.data.drop_first_position else 0
            b = cfg.eval.batch_contexts
            target = mask_budget(cfg)
            val = store.rows(cfg.data.val)
            solve = neurons.SOLVE_CONTEXTS[neurons.SETTINGS[cfg.run.test].test]
            mask.gate_scale = solve_mask_scale(model, mask, val[:solve], b, first, target)["gate_scale"]
            rows = val[solve:]
            if args.kind == "swap":
                k = [round(target) // mask.n_layers] * mask.n_layers
                out = U.swap_sets(model, mask, k, rows[:16 if args.quick else 200], b, first)
                if mask.cfg.mask.kind == "threshold":
                    out["threshold_attribution_rank_correlation"] = attribution_agreement(mask, rows[200:216 if args.quick else 264], b, first)
            elif args.kind == "apart":
                out = U.correction_apart(model, mask, rows[:16 if args.quick else 200], b, first)
            elif args.kind in ("replaced", "directions"):
                # the plan of 25 Nov, item 3: the scalar is fitted on contexts that are not scored
                out = U.correction_replaced(model, mask, rows[200:208 if args.quick else 264], rows[:16 if args.quick else 200], b, first)
            else:
                # 1,024-token contexts with a 50k vocabulary: four contexts a batch fit a 24 GB card, eight do not (seen 24 Nov)
                out = U.role_transfer(model, mask, rows[:16 if args.quick else args.contexts], b if rows.shape[1] < 1024 else 2, first,
                                      n_neurons=4 if args.quick else args.neurons)
            out.update({"run": run.name, "gate_scale": mask.gate_scale, "target": target, "quick": args.quick})
            (run / (("quick-" if args.quick else "") + FILES[args.kind])).write_text(json.dumps(out, indent=1) + "\n")
            print(f"{args.kind} {run.name}: written", flush=True)
        except Exception:  # noqa: BLE001 - one run's failure must not cost the others
            failed.append(run.name)
            print(f"{args.kind} {run.name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
