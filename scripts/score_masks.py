"""Score finished neuron-mask runs again at their budget (plan of 2026-11-17, task 1):

    python scripts/score_masks.py 't3-*' --solve-contexts 100 --contexts 1000
    python scripts/score_masks.py 't3q-*' --solve-contexts 400 --contexts 2000

Each run's common scale is solved on the first ``--solve-contexts`` validation rows so that it keeps its budget
(``evaluation.mask.mask_budget``), then the first ``--contexts`` rows of its evaluation split are scored; the result
goes into its ``final.json`` as ``eval_matched``. A run that already has one is left alone unless ``--again``.
The model is loaded once per model name. A run without a checkpoint is named and left out.
"""

import argparse
import json
from pathlib import Path

import yaml

from lsae.evaluation.mask import score_matched
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--solve-contexts", type=int, required=True)
    parser.add_argument("--contexts", type=int, required=True)
    parser.add_argument("--again", action="store_true")
    args = parser.parse_args()
    models = {}
    for run_dir in sorted({p for pattern in args.patterns for p in args.runs.glob(pattern)}):
        final_path = run_dir / "final.json"
        if not final_path.exists() or not (run_dir / "checkpoint.pt").exists():
            print(f"{run_dir.name}: no finished run with a checkpoint; left out", flush=True)
            continue
        if "eval_matched" in json.loads(final_path.read_text()) and not args.again:
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        if cfg["trainable"]["kind"] != "neuron_mask":
            continue
        key = (cfg["model"]["name"], cfg["run"]["device"])
        if key not in models:
            models[key] = load_model(*key)
        out = score_matched(run_dir, models[key], args.solve_contexts, args.contexts)
        print(f"{run_dir.name}: active {out['active']:.1f} (target {out['solved_on']['target']:.0f}), kl {out['kl']:.4f}, "
              f"scale {out['gate_scale']:.4f}", flush=True)


if __name__ == "__main__":
    main()
