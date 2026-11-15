"""Score finished global-threshold runs at the threshold that ships: ``python scripts/rescore_averaged.py 'c2-gthr-v2-*'``.

The threshold that ships is the geometric mean of the threshold over the last 5% of training steps (decided by the
lead author on 2026-11-15). A run that did not keep that mean itself is scored again here from its checkpoint and its
per-step log; the result goes into its ``final.json`` as ``eval_averaged`` and the first evaluation stays. Nothing
is trained.
"""

import argparse
from pathlib import Path

import yaml

from lsae.evaluation.reads import rescore_averaged
from lsae.experiments.controller import AVERAGE_SHARE
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    models = {}
    for run_dir in sorted({path for pattern in args.patterns for path in args.runs.glob(pattern)}):
        if not (run_dir / "checkpoint.pt").exists() or not (run_dir / "final.json").exists():
            print(f"{run_dir.name}: no finished run with a checkpoint; left out", flush=True)
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        key = (cfg["model"]["name"], cfg["run"]["device"])
        if key not in models:
            models[key] = load_model(*key)
        scored = rescore_averaged(run_dir, models[key], AVERAGE_SHARE)
        print(f"{run_dir.name}: L0 {scored['l0']:.3f} explained variance {scored['explained_variance']:.4f} "
              f"loss increase {scored['ce_delta']:.4f}", flush=True)


if __name__ == "__main__":
    main()
