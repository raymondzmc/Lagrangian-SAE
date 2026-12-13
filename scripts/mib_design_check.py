"""Stage C's design check (plan of 23 Nov; plans/archive/2026-11-24-one-run.md, D7): the shared size axis on GPT-2 small's
MIB IOI, seed 42, and the three faults of the pilot of 18 Nov repaired. Writes ``runs/stC-design-gpt2/final.json``.

    python scripts/mib_design_check.py [--quick]

The axis: every method chooses among MLP neurons only, attention is intact, a dropped neuron takes its value on the
counterfactual prompt. Size two ways: neurons active per token, and distinct neurons used anywhere on the test split.
- task-trained thresholds (the pilot's arm B, its settings) and uniform per-token top-k: both sizes at each budget;
- a fixed circuit of the K neurons with the highest task attribution (the answer's logit difference, total
  derivative): the pilot's attribution reference repaired, and the fixed-circuit baseline on the same axis;
- the middle-budget check that replaces the full-budget one: at 30% the task-trained mask must be on its count
  (within 1%) and more faithful than a random per-token mask of the same count;
- the re-initialised control at 5%, this time with its training log, its count and its mask kept.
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

SEED, MIDDLE, REINIT = 42, 0.30, 0.05


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("runs/stC-design-gpt2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    from datasets import load_dataset

    device = args.device
    out_dir = args.out if not args.quick else args.out.with_name(args.out.name + "-quick")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.quick:
        pilot.STEPS = 20
    model = load_model("gpt2", device)
    data = load_dataset("mib-bench/ioi")
    splits = {}
    for split in ("train", "validation", "test"):
        rows = list(data[split])[:200] if args.quick else list(data[split])
        splits[split] = ds.ioi_pairs(model, rows, device)[0]
    train, val, test = splits["train"], splits["validation"], splits["test"]
    calibration = [p.clean for p in ds.chunks(train, pilot.BATCH)][:pilot.CALIBRATION_BATCHES]
    layers = model.cfg.n_layers
    scores = ds.task_attribution(model, train)
    out = {"run": out_dir.name, "seed": SEED, "quick": args.quick, "rows": []}

    def read(mask, k: int) -> dict:
        mask.gate_scale = ds.solve_share(model, mask, val, target=float(k))
        r = {**ds.score(model, mask, test), "distinct": ds.distinct_neurons(model, mask, test)}
        mask.gate_scale = 1.0
        return r

    shares = neurons.SHARES[1:2] + (MIDDLE,) if args.quick else neurons.SHARES
    for share in shares:
        k = neurons.budget(neurons.GPT2, share)
        trained, log = pilot.task_trained(model, k, SEED, train, calibration, device)
        torch.save(trained.state_dict(), out_dir / f"B-K{k}-s{SEED}.pt")
        rows = {"task-trained": read(trained, k),
                "topk-uniform": read(pilot.fresh(model, {"kind": "topk_layer", "k": [k // layers] * layers}, calibration, device), k),
                "fixed-attribution": ds.static_score(model, ds.top_neurons(scores, k), test)}
        if share == MIDDLE:
            random = read(pilot.fresh(model, {"kind": "topk_layer", "k": [k // layers] * layers, "score": "random", "seed": SEED}, calibration, device), k)
            rows["random"] = random
            t = rows["task-trained"]
            out["middle_budget_check"] = {"k": k, "on_count": abs(t["active"] - k) <= 0.01 * k,
                                          "above_random": t["faithfulness"] > random["faithfulness"],
                                          "task_trained": t["faithfulness"], "random": random["faithfulness"]}
        for arm, r in rows.items():
            out["rows"].append({"arm": arm, "k": k, "share": share, "faithfulness": r["faithfulness"],
                                "active_per_token": r["active"], "distinct": r["distinct"]})
            print(f"{arm} K{k}: faithfulness {r['faithfulness']:.3f}, per token {r['active']:.0f}, distinct {r['distinct']}", flush=True)
        (out_dir / "final.json").write_text(json.dumps(out, indent=1) + "\n")

    # the re-initialised control, with what the pilot did not keep
    from transformer_lens import HookedTransformer

    k = neurons.budget(neurons.GPT2, REINIT)
    torch.manual_seed(0)
    fresh_model = HookedTransformer(model.cfg)
    fresh_model.init_weights()
    fresh_model.eval()
    for parameter in fresh_model.parameters():
        parameter.requires_grad_(False)
    control, log = pilot.task_trained(fresh_model, k, SEED, train, calibration, device)
    torch.save(control.state_dict(), out_dir / f"reinit-B-K{k}-s{SEED}.pt")
    control.gate_scale = ds.solve_share(fresh_model, control, val, target=float(k))
    topk = pilot.fresh(fresh_model, {"kind": "topk_layer", "k": [k // layers] * layers}, calibration, device)
    kl_mask, kl_topk = ds.last_position_kl(fresh_model, control, test), ds.last_position_kl(fresh_model, topk, test)
    out["reinitialised"] = {"k": k, "log": log, "active_per_token": ds.score(fresh_model, control, test)["active"],
                            "gate_scale": control.gate_scale, "kl_last_mask": kl_mask, "kl_last_topk": kl_topk,
                            "lead_over_topk": 1 - kl_mask / kl_topk}
    out["environment"] = environment(device)
    (out_dir / "final.json").write_text(json.dumps(out, indent=1) + "\n")
    print("design check written", flush=True)


if __name__ == "__main__":
    main()
