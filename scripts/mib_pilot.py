"""Gate 4's pilot of the plan of 2026-11-17: GPT-2 small on MIB's IOI (``lsae.experiments.downstream`` says what is MIB's
and what is ours). Runs on a GPU; writes ``runs/g4-pilot-gpt2/final.json`` and the trained masks beside it.

    python scripts/mib_pilot.py

Arm A needs the learned runs of gate 1 under ``runs/`` (config and checkpoint): ``t3-M-dual-K{732,1848,3684}-s*`` and
``ng-M-dual-K{11064,18432}-s*``.

Fixed here, before any run: 500 steps of 32 prompt pairs, learning rate 0.1 with T3's schedule, T3's multiplier (step
0.1, gain 1) and kernel width (0.2); thresholds and scales calibrated on the first 16 batches of the train split;
the common scale solved on the validation split; every number from the test split. The re-initialised control
is GPT-2 small's architecture with fresh weights (seed 0), read on the KL of the last position to its own output.
"""

import argparse
import json
import statistics
from pathlib import Path

import torch
import yaml

from lsae.build import build_objective, build_trainable
from lsae.config import NeuronMaskSection, ObjectiveSection, RunConfig
from lsae.experiments import downstream as ds
from lsae.experiments import neurons
from lsae.run import load_model
from lsae.trainables.mask import NeuronMask
from lsae.training.runlog import environment

STEPS, BATCH, LR, CALIBRATION_BATCHES = 500, 32, 0.1, 16
REINIT_SHARE = 0.05


def objective(k: int):
    return build_objective(ObjectiveSection.model_validate({"terms": [{
        "count": "active", "target": float(k), "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
        "controller": {"kind": "pi", "step_size": neurons.STEP_SIZE, "proportional_gain": neurons.PROPORTIONAL_GAIN,
                       "initial": 0.0}}]}))


def fresh(model, mask: dict, calibration: list[torch.Tensor], device: str) -> NeuronMask:
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": mask, "calibration_batches": CALIBRATION_BATCHES,
                                                "off_value": "mean"})
    m = NeuronMask(section, model, first_position=1).to(device)
    m.prepare(calibration)
    return m


def task_trained(model, k: int, seed: int, train, calibration, device: str) -> tuple[NeuronMask, list[dict]]:
    torch.manual_seed(seed)
    m = fresh(model, {"kind": "threshold", "bandwidth": 0.2, "initial_active": float(k)}, calibration, device)
    log = ds.train_task_mask(model, m, objective(k), train, STEPS, BATCH, LR, seed)
    return m, log


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/g4-pilot-gpt2"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from datasets import load_dataset

    device = args.device
    args.out.mkdir(parents=True, exist_ok=True)
    model = load_model("gpt2", device)
    data = load_dataset("mib-bench/ioi")
    splits, dropped = {}, {}
    for split in ("train", "validation", "test"):
        splits[split], dropped[split] = ds.ioi_pairs(model, list(data[split]), device)
    train, val, test = splits["train"], splits["validation"], splits["test"]
    calibration = [p.clean for p in ds.chunks(train, BATCH)][:CALIBRATION_BATCHES]
    total = model.cfg.n_layers * model.cfg.d_mlp
    out = {"run": "g4-pilot-gpt2", "examples": dropped, "settings": {"steps": STEPS, "batch": BATCH, "lr": LR,
           "counterfactual": ds.COUNTERFACTUAL, "calibration_batches": CALIBRATION_BATCHES}, "arms": {}}

    def record(arm: str, k: int, seed, mask) -> dict:
        mask.gate_scale = ds.solve_share(model, mask, val, target=float(k))
        result = {**ds.score(model, mask, test), "kl_last": ds.last_position_kl(model, mask, test),
                  "gate_scale": mask.gate_scale, "k": k, "seed": seed}
        mask.gate_scale = 1.0
        out["arms"].setdefault(arm, []).append(result)
        print(f"{arm} K{k} s{seed}: faithfulness {result['faithfulness']:.3f} at share {result['share']:.3f}", flush=True)
        (args.out / "final.json").write_text(json.dumps(out, indent=1) + "\n")
        return result

    for share in neurons.SHARES:
        k = neurons.budget(neurons.GPT2, share)
        for seed in neurons.SEEDS:
            mask, log = task_trained(model, k, seed, train, calibration, device)
            torch.save(mask.state_dict(), args.out / f"B-K{k}-s{seed}.pt")
            record("B", k, seed, mask)["log"] = log
            name = f"t3-M-dual-K{k}-s{seed}" if k in neurons.GPT2.budgets else f"ng-M-dual-K{k}-s{seed}"
            run_dir = args.runs / name
            if (run_dir / "checkpoint.pt").exists():
                cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
                cfg["run"]["device"] = device
                agnostic = build_trainable(RunConfig.model_validate(cfg), model).to(device)
                agnostic.load_state_dict(torch.load(run_dir / "checkpoint.pt", map_location=device, weights_only=True)["trainable"])
                record("A", k, seed, agnostic)
        record("topk-uniform", k, None, fresh(model, {"kind": "topk_layer", "k": [k // 12] * 12}, calibration, device))
        record("attribution", k, None, fresh(model, {"kind": "topk_pooled", "k": k, "score": "attribution"}, calibration, device))
    everything = fresh(model, {"kind": "threshold", "bandwidth": 0.2, "initial_active": float(total)}, calibration, device)
    with torch.no_grad():
        everything.threshold.fill_(0.0)
    full = {**ds.score(model, everything, test), "k": total}
    out["full_budget"] = full

    # the re-initialised control: arm B and uniform top-k at 5%, read on the last position's KL to the model's own output
    k = neurons.budget(neurons.GPT2, REINIT_SHARE)
    from transformer_lens import HookedTransformer

    torch.manual_seed(0)
    random = HookedTransformer(model.cfg)
    random.init_weights()
    random.eval()
    for parameter in random.parameters():
        parameter.requires_grad_(False)
    random_calibration = calibration
    random_topk = fresh(random, {"kind": "topk_layer", "k": [k // 12] * 12}, random_calibration, device)
    kl_topk_random = ds.last_position_kl(random, random_topk, test)
    lead_random, lead_trained = [], []
    trained_topk = next(r for r in out["arms"]["topk-uniform"] if r["k"] == k)["kl_last"]
    for seed in neurons.SEEDS:
        mask, _ = task_trained(random, k, seed, train, random_calibration, device)
        mask.gate_scale = ds.solve_share(random, mask, val, target=float(k))
        lead_random.append(1 - ds.last_position_kl(random, mask, test) / kl_topk_random)
        trained = next(r for r in out["arms"]["B"] if r["k"] == k and r["seed"] == seed)["kl_last"]
        lead_trained.append(1 - trained / trained_topk)
    out["reinitialised"] = {"k": k, "lead_over_topk_random": lead_random, "lead_over_topk_trained": lead_trained,
                            "kl_topk_random": kl_topk_random, "kl_topk_trained": trained_topk}

    curve = []
    for share in neurons.SHARES:
        k = neurons.budget(neurons.GPT2, share)
        cell = [r for r in out["arms"]["B"] if r["k"] == k]
        curve.append((statistics.fmean(r["share"] for r in cell), statistics.fmean(r["faithfulness"] for r in cell)))
    curve.append((full["share"], full["faithfulness"]))
    out["curve_B"] = curve
    out["answer"] = ds.pilot_answer(curve, full["faithfulness"], lead_trained, lead_random)
    out["environment"] = environment(device)
    (args.out / "final.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"pilot answer: {out['answer']}", flush=True)


if __name__ == "__main__":
    main()
