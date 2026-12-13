"""Sparse probing of finished mask runs, and of the unmasked model, on the 113 binary datasets of Kantamneni et al.
(plans/archive/2026-11-25-qwen3.md, section 4; ``lsae.experiments.probing``):

    python scripts/sparse_probe.py --data data/probing --unmasked nq06 runs/nq06-topk-uniform-K4312-s42 ...
    add --quick to run three datasets at two values of k (a full-size check before the real job)

Each run gets ``probing.json`` (``quick-probing.json`` with ``--quick``): per dataset and k, the units chosen and
the test AUC; the mean over datasets at each k; and the seconds the forward passes and the probes took. The
unmasked model of a test goes to ``runs/<test>-unmasked-probe/``. A threshold mask is put at its matched count first.
"""

import argparse
import json
import os
import time
import traceback
import warnings
from pathlib import Path

import torch
import yaml

from lsae.evaluation.mask import mask_budget, solve_mask_scale
from lsae.experiments import improve, neurons
from lsae.experiments import probing as P
from lsae.run import load_model, load_run
from lsae.training.runlog import environment

MAX_TOKENS, BATCH_TOKENS = 256, 8192   # no logits are computed, so a batch of 32 full contexts fits


def cores(limit: int = 32) -> int:
    """The cores this container may use: its cgroup quota where it has one (``nproc`` reports the host's), else the count."""
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            return max(1, min(limit, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return max(1, min(limit, os.cpu_count() or 4))


def probe_model(model, mask, datasets, ids_of: dict, args, device) -> dict:
    from joblib import Parallel, delayed

    ks = (1, 16) if args.quick else tuple(args.ks)
    prepared, started = {}, time.time()
    for name, path in datasets:
        if name not in ids_of:
            prompts, y = P.read_dataset(path)
            ids_of[name] = (P.tokenize(model.tokenizer, prompts, MAX_TOKENS), y)
        ids, y = ids_of[name]
        units = P.last_token_units(model, mask, ids, BATCH_TOKENS, device)
        prepared[name] = P.prepare(units, y, ks, random_seed=args.random_seed)
        del units
    forward_seconds, started = time.time() - started, time.time()

    def fit(p):
        warnings.filterwarnings("ignore")   # saga reports every fit that stops at its iteration limit
        return P.fit_prepared(p, ks, args.penalty)

    fitted = Parallel(n_jobs=args.jobs)(delayed(fit)(prepared[name]) for name, _ in datasets)
    by_dataset = {name: rows for (name, _), rows in zip(datasets, fitted)}
    return {"datasets": len(datasets), "penalty": args.penalty, "max_tokens": MAX_TOKENS, "ks": list(ks),
            "mean_test_auc": P.summary(by_dataset), "mean_random_test_auc": P.random_summary(by_dataset), "forward_seconds": forward_seconds, "probe_seconds": time.time() - started,
            "jobs": args.jobs, "by_dataset": by_dataset}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--unmasked", nargs="*", default=[], help="tests whose unmasked model is probed (nq06, nq17)")
    parser.add_argument("--penalty", choices=["l1", "l2"], default="l1")
    parser.add_argument("--jobs", type=int, default=cores(), help="probes fitted side by side (default: the cores this container may use, at most 32)")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--ks", nargs="+", type=int, default=list(P.KS), help="numbers of units probed")
    parser.add_argument("--random-seed", type=int, default=None, help="also probe this draw of as many random units (the control)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"   # one thread a probe; the probes of a model run side by side
    datasets = P.binary_datasets(args.data)
    datasets = datasets[:3] if args.quick else datasets
    prefix = "quick-" if args.quick else ""
    models, ids_of, failed = {}, {}, []

    def model_of(name: str):
        if name not in models:
            models[name] = load_model(name, args.device)
            ids_of[name] = {}
        return models[name]

    for test in args.unmasked:
        out = Path("runs") / f"{test}-unmasked-probe"
        try:
            name = (neurons.SETTINGS | improve.SETTINGS)[test].model
            result = probe_model(model_of(name), None, datasets, ids_of[name], args, args.device)
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{prefix}probing.json").write_text(json.dumps({"run": out.name, "model": name, "quick": args.quick, **result,
                                                                    "environment": environment(args.device)}) + "\n")
            print(f"probe {out.name}: written, forward {result['forward_seconds']:.0f} s, probes {result['probe_seconds']:.0f} s", flush=True)
        except Exception:  # noqa: BLE001 - one model's failure must not cost the others
            failed.append(out.name)
            print(f"probe {out.name}: FAILED\n{traceback.format_exc()}", flush=True)
    for run in args.runs:
        try:
            raw = yaml.safe_load((run / "config.yaml").read_text())
            name = raw["model"]["name"]
            cfg, store, model, mask = load_run(run, model_of(name))
            first = 1 if cfg.data.drop_first_position else 0
            solve = cfg.eval.matched.contexts if cfg.run.test not in neurons.SETTINGS else neurons.SOLVE_CONTEXTS[neurons.SETTINGS[cfg.run.test].test]
            mask.gate_scale = solve_mask_scale(model, mask, store.rows(cfg.data.val)[:solve], cfg.eval.batch_contexts, first,
                                               mask_budget(cfg))["gate_scale"]
            result = probe_model(model, mask, datasets, ids_of[name], args, args.device)
            (run / f"{prefix}probing.json").write_text(json.dumps({"run": run.name, "model": name, "quick": args.quick,
                                                                    "gate_scale": mask.gate_scale, **result,
                                                                    "environment": environment(args.device)}) + "\n")
            print(f"probe {run.name}: written, forward {result['forward_seconds']:.0f} s, probes {result['probe_seconds']:.0f} s", flush=True)
        except Exception:  # noqa: BLE001
            failed.append(run.name)
            print(f"probe {run.name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
