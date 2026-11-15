"""Stage 3a's extra readouts from finished runs' checkpoints: ``python scripts/readouts.py 'c3-*' [--no-probe]``.

Writes ``readouts.json`` into each run's directory: the two decoder scores of arXiv 2508.16560 and sparse probing
on two public text-classification sets (``lsae.evaluation.readouts``). Nothing is trained but the probes.
"""

import argparse
import json
from pathlib import Path

import yaml

from lsae.evaluation.readouts import read_readouts
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--no-probe", action="store_true")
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
        out = read_readouts(run_dir, models[key], probe=not args.no_probe)
        line = {"cosine": round(out["decoder_pairwise_cosine"], 5), "projection": out["decoder_projection_score"],
                "probing": {k: round(v, 4) for k, v in out.get("probing", {}).get("mean", {}).items()}}
        print(f"{run_dir.name}: {json.dumps(line)}", flush=True)


if __name__ == "__main__":
    main()
