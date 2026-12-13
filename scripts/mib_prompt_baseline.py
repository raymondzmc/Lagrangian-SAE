"""The circuit pilot's per-prompt attribution baselines (plans/archive/2026-11-25-before-b-and-c.md, item 4), on the design
check's set-up: GPT-2 small, MIB IOI, the test split, seed 42, the five budgets. No training: the task-trained masks
are the design check's saved ones. Writes ``runs/stC-design-gpt2/prompt_baseline.json``.

    python scripts/mib_prompt_baseline.py [--quick]

Per budget: the task-trained mask and uniform top-k (scored again, as a check against ``final.json``), the fixed
attribution circuit, and the two per-prompt baselines of ``lsae.experiments.downstream.prompt_keep``.
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import mib_pilot as pilot  # noqa: E402

from lsae.experiments import downstream as ds  # noqa: E402
from lsae.experiments import neurons  # noqa: E402
from lsae.run import load_model  # noqa: E402
from lsae.training.runlog import environment  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("runs/stC-design-gpt2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    from datasets import load_dataset

    device = args.device
    model = load_model("gpt2", device)
    data = load_dataset("mib-bench/ioi")
    limit = 200 if args.quick else None
    splits = {s: ds.ioi_pairs(model, list(data[s])[:limit], device)[0] for s in ("train", "validation", "test")}
    train, val, test = splits["train"], splits["validation"], splits["test"]
    calibration = [p.clean for p in ds.chunks(train, pilot.BATCH)][:pilot.CALIBRATION_BATCHES]
    layers = model.cfg.n_layers
    scores = ds.task_attribution(model, train)
    rows = []
    for share in (neurons.SHARES[:2] if args.quick else neurons.SHARES):
        k = neurons.budget(neurons.GPT2, share)
        trained = pilot.fresh(model, {"kind": "threshold", "bandwidth": 0.2, "initial_active": float(k)}, calibration, device)
        trained.load_state_dict(torch.load(args.dir / f"B-K{k}-s42.pt", map_location=device, weights_only=True))
        topk = pilot.fresh(model, {"kind": "topk_layer", "k": [k // layers] * layers}, calibration, device)
        found = {}
        for arm, mask in (("task-trained", trained), ("topk-uniform", topk)):
            mask.gate_scale = ds.solve_share(model, mask, val, target=float(k))
            found[arm] = ds.score(model, mask, test)
            mask.gate_scale = 1.0
        found["fixed-attribution"] = ds.static_score(model, ds.top_neurons(scores, k), test)
        for per in ("neurons", "pairs"):
            found[f"prompt-{per}"] = ds.prompt_attribution_score(model, test, k, per)
        for arm, r in found.items():
            rows.append({"arm": arm, "k": k, "share": share, "faithfulness": r["faithfulness"], "active_per_token": r["active"],
                         **{key: r[key] for key in ("distinct", "distinct_half", "distinct_all") if key in r}})
            print(f"{arm} K{k}: faithfulness {r['faithfulness']:.3f}, per token {r['active']:.0f}", flush=True)
    out = {"run": args.dir.name, "seed": 42, "quick": args.quick, "prompts": sum(len(p.right) for p in test), "rows": rows,
           "environment": environment(device)}
    (args.dir / (("quick-" if args.quick else "") + "prompt_baseline.json")).write_text(json.dumps(out, indent=1) + "\n")
    print("prompt baseline written", flush=True)


if __name__ == "__main__":
    main()
