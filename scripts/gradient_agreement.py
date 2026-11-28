"""Gradient agreement at finished runs' checkpoints (Amendment 1 of the improvement loop's brief, B2), on a GPU:

    python scripts/gradient_agreement.py runs/<id> ... [--batches 64] [--quick]   -> gradient_agreement.json in each run

For group sizes 1 to 32: the cosine between the mean KL gradients of two disjoint groups of batches, for the
selection numbers and the correction separately, and the share of gradient entries that are exactly zero. Nothing is
trained. ``--quick``: 4 batches, sizes 1 and 2, written to quick-gradient_agreement.json (a full-size check).
"""

import argparse
import traceback
from pathlib import Path

import yaml

from lsae.experiments import agreement
from lsae.run import load_model, load_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    models, failed = {}, []
    for run in args.runs:
        try:
            raw = yaml.safe_load((run / "config.yaml").read_text())
            name = raw["model"]["name"]
            if name not in models:
                models[name] = load_model(name, raw["run"]["device"])
            cfg, store, _, mask = load_run(run, models[name])
            result = agreement.measure(cfg, store, mask, 4 if args.quick else args.batches, (1, 2) if args.quick else agreement.SIZES)
            print(f"{run.name}: {agreement.write(run, result, args.quick)}", flush=True)
            del mask
        except Exception:  # noqa: BLE001 - one run's failure must not cost the others
            failed.append(run.name)
            print(f"{run.name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
