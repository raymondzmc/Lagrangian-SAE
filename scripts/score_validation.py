"""Score finished mask runs at K on their validation rows (the rate follow-up of 21 Nov):

    python scripts/score_validation.py runs/nq-M-dual-lr0.01-* runs/nql-M-dual-K35016-s*      (on a rented GPU)
    python scripts/score_validation.py --merge runs/...                                      (on the laptop)

The common scale is solved on the first validation rows the matched scoring solves on (400 for Qwen, 100 for
GPT-2), then the next 600 rows are scored (``lsae.experiments.drift.validation_at_k``); the result goes to
``validation_matched.json`` in each run. ``--merge`` adds those files to the runs' final.json, after fetching.
"""

import argparse
import traceback
from pathlib import Path

import yaml

from lsae.experiments import drift, neurons
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--contexts", type=int, default=600)
    args = parser.parse_args()
    models, failed = {}, []
    for run in args.runs:
        if args.merge:
            drift.merge_validation(run)
            continue
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        try:
            name = cfg["model"]["name"]
            if name not in models:
                models[name] = load_model(name, cfg["run"]["device"])
            test = cfg["run"]["test"]
            solve = neurons.SOLVE_CONTEXTS[neurons.SETTINGS[test].test]
            out = drift.validation_at_k(run, models[name], solve_contexts=solve, contexts=args.contexts)
            print(f"{run.name}: kl {out['kl']:.4f} active {out['active']:.0f}", flush=True)
        except Exception:  # noqa: BLE001 - one run's failure must not cost the others
            failed.append(run.name)
            print(f"{run.name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
