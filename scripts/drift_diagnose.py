"""The drift diagnosis on finished runs (plans/archive/2026-11-20-debug-high-percentage-activations):

    python scripts/drift_diagnose.py runs/nq-M-dual-snap-K35016-s42 runs/ng-M-dual-snap-K11064-s42 ... --first-is-target
    python scripts/drift_diagnose.py runs/nq-M-dual-acc4-K35016-s42 ... --curve-only

Each run's snapshots are scored at K on the same validation rows, and (without ``--curve-only``) measured at the
start, the middle point and the end (``lsae.experiments.drift.diagnose``). With ``--first-is-target`` the first run
is the drifting one: its middle point is its worst snapshot after warm-up, and every later run is measured at the
same fraction of its training. A run with no snapshots but validation points in its ``final.json`` (a top-k run,
whose count is K at every step) has those points written as its curve. Each run's result goes to its
``diagnosis.json``; a run that fails is reported and the others still go on.
"""

import argparse
import json
import traceback
from pathlib import Path

import yaml

from lsae.experiments import drift
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--first-is-target", action="store_true")
    parser.add_argument("--curve-only", action="store_true")
    parser.add_argument("--neurons", type=int, default=200)
    parser.add_argument("--delta", type=float, default=0.05)
    args = parser.parse_args()
    models, mid_fraction, failed = {}, None, []
    for index, run in enumerate(args.runs):
        cfg = yaml.safe_load((run / "config.yaml").read_text())
        try:
            if not (run / "snapshots").exists():
                final = json.loads((run / "final.json").read_text())
                out = {"run": run.name, "trajectory": final["validation"], "source": "validate_at (count fixed at K)"}
            else:
                name = cfg["model"]["name"]
                if name not in models:
                    models[name] = load_model(name, cfg["run"]["device"])
                out = drift.diagnose(run, models[name], neurons=args.neurons, delta=args.delta,
                                     mid_fraction=mid_fraction, curve_only=args.curve_only)
                if args.first_is_target and index == 0 and not args.curve_only:
                    mid_fraction = out["points"]["mid"] / out["points"]["end"]
            (run / "diagnosis.json").write_text(json.dumps(out, indent=1) + "\n")
            print(f"{run.name}: written", flush=True)
        except Exception:  # noqa: BLE001 - one run's failure must not cost the others
            failed.append(run.name)
            print(f"{run.name}: FAILED\n{traceback.format_exc()}", flush=True)
    if failed:
        raise SystemExit(f"failed: {' '.join(failed)}")


if __name__ == "__main__":
    main()
