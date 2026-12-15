"""The registered interpretability search (plans/2026-12-15-interpretability-search.md): preparation and measures.

    python scripts/interp.py prepare --test il06 --split discovery [--quick]
        every condition of each seed of the split set exactly (count; the method scaled to each baseline's KL on
        validation rows), its KL on the test rows as a check, every unit's usage, and the pool of units
        -> runs/interp/<split>-<test>/prepared.json and prepared.npz
    python scripts/interp.py measure c2_firing_effect --test il06 --split discovery [--quick]
        runs lsae.experiments.interp.measures.<name>.run(ctx) -> runs/interp/<split>-<test>/<name>.json (and .npz)

--quick: 16 contexts of each kind of text and 4 draws a layer, into runs/interp/quick-<split>-<test>/ (a check that
the job runs end to end on the real model before the real one).
"""

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from lsae.experiments.interp import assets, context as C, pool
from lsae.config import load_config
from lsae.run import _token_store, load_model
from lsae.training.runlog import environment


def model_and_store(test: str, seeds, runs: Path, device: str):
    """The model as the arms' runs load it, and their token file."""
    for seed in seeds:
        run = assets.find(test, "method", assets.MATCHED_AT, seed, runs)
        if run is not None:
            cfg = load_config(run / "config.yaml")
            if cfg.model.name != assets.MODELS[test]:
                raise SystemExit(f"{run.name} is a run of {cfg.model.name}, not {assets.MODELS[test]}")
            return load_model(cfg.model.name, device, cfg.model.dtype), _token_store(cfg)[0]
    raise SystemExit(f"no checkpoint of the method at {assets.MATCHED_AT} a layer for {test} in {runs}")


def prepare(args) -> None:
    spec = C.SPLITS[args.split]
    seeds = spec["seeds"][args.test]
    model, store = model_and_store(args.test, seeds, args.runs, args.device)
    out = C.folder(args.split, args.test, args.quick, args.root)
    ctx = C.Context(args.test, args.split, model, store, out, args.quick, args.runs)
    record, arrays, usages = {}, {}, {}
    started = time.time()
    for seed in seeds:
        arms, how = assets.conditions(args.test, seed, model, args.runs)
        missing = [key for key in C.CORE if key not in arms]
        if missing:
            raise SystemExit(f"seed {seed} of {args.test} has no checkpoint for {missing}")
        for key, arm in arms.items():
            how[key]["test"] = assets.kl_of(model, arm, ctx.rows("test"))
            used = pool.usage(arm, ctx.rows("usage"), arm.cfg.eval.batch_contexts)
            how[key]["usage_tokens"] = used["tokens"]
            how[key]["usage_a_token"] = float(used["counts"].sum() / used["tokens"])
            arrays[f"usage|{seed}|{key}"] = used["counts"]
            if key in C.CORE:
                usages[f"{seed}|{key}"] = used["counts"]
            print(f"s{seed} {key}: test KL {how[key]['test']['kl']:.4f} at {how[key]['test']['active']:.1f} kept a token", flush=True)
        record[str(seed)] = how
        ctx.batch_contexts = arms[C.CORE[0]].cfg.eval.batch_contexts
        del arms
    per_layer = C.QUICK["per_layer"] if args.quick else spec["per_layer"]
    exclude = None
    if args.exclude_pool:
        exclude = np.load(args.exclude_pool)["units"]
    drawn = pool.draw(usages, per_layer, spec["pool_seed"], exclude)
    arrays["units"], arrays["q"] = drawn["units"], drawn["q"]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "prepared.npz", **arrays)
    (out / "prepared.json").write_text(json.dumps({
        "test": args.test, "split": args.split, "quick": args.quick, "seeds": list(seeds), "rows": spec["rows"],
        "validation": C.VALIDATION, "test_rows": C.TEST, "core": list(C.CORE), "per_layer": per_layer, "pool_seed": spec["pool_seed"],
        "pool_excludes": str(args.exclude_pool) if args.exclude_pool else None, "distinct_units": int(len(np.unique(drawn["units"], axis=0))),
        "batch_contexts": ctx.batch_contexts, "record": record, "seconds": time.time() - started,
        "environment": environment(args.device)}, indent=1))
    print(f"prepared {out}: {len(drawn['units'])} draws, {len(np.unique(drawn['units'], axis=0))} distinct units")


def measure(args) -> None:
    spec = C.SPLITS[args.split]
    model, store = model_and_store(args.test, spec["seeds"][args.test], args.runs, args.device)
    ctx = C.load(args.test, args.split, model, store, args.quick, args.runs, args.root)
    module = importlib.import_module(f"lsae.experiments.interp.measures.{args.name}")
    started = time.time()
    result = module.run(ctx)
    arrays = result.pop("arrays", None)
    path = ctx.save(args.name, {"measure": args.name, "test": args.test, "split": args.split, "quick": args.quick, **result,
                                "seconds": time.time() - started, "environment": environment(args.device)}, arrays)
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["prepare", "measure"])
    parser.add_argument("name", nargs="?")
    parser.add_argument("--test", required=True, choices=sorted(assets.MODELS))
    parser.add_argument("--split", required=True, choices=sorted(C.SPLITS))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--root", type=Path, default=Path("runs/interp"))
    parser.add_argument("--exclude-pool", type=Path, default=None, help="a prepared.npz whose pool's units are not drawn again")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.manual_seed(0)
    if args.what == "prepare":
        prepare(args)
    else:
        if not args.name:
            raise SystemExit("measure needs a name: a module of lsae.experiments.interp.measures")
        measure(args)


if __name__ == "__main__":
    main()
