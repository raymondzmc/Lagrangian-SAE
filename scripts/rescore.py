"""Score finished runs again from their checkpoints: ``python scripts/rescore.py 'sc-*' [--write]``.

Prints, for each run, whether the evaluation recorded in ``final.json`` is reproduced. With
``--write`` a run whose numbers differ gets the new evaluation, and the one first recorded
is kept beside it as ``eval_first``. Meant to be run with nothing else on the device: on
2026-11-12 one run scored while four jobs shared the laptop's GPU recorded 16.13 active
latents for a TopK dictionary that keeps exactly 16.
"""

import argparse
import json
from pathlib import Path

import yaml

from lsae.run import evaluate_run, load_model

KEYS = ("l0", "explained_variance", "ce_delta", "dead_frac")


def differs(first: dict, again: dict, tolerance: float) -> list[str]:
    """The keys on which two evaluations of one checkpoint disagree by more than ``tolerance``, relatively."""
    return [key for key in KEYS if key in first
            and abs(first[key] - again[key]) > tolerance * max(abs(first[key]), abs(again[key]), 1e-12)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pattern")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--tolerance", type=float, default=1e-3)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    models, changed = {}, 0
    paths = sorted(args.runs.glob(f"{args.pattern}/final.json"))
    for path in paths:
        final = json.loads(path.read_text())
        if "eval_first" in final or not (path.parent / "checkpoint.pt").exists():
            continue
        cfg = yaml.safe_load((path.parent / "config.yaml").read_text())
        key = (cfg["model"]["name"], cfg["run"]["device"])
        if key not in models:
            models[key] = load_model(*key)
        again = evaluate_run(path.parent, model=models[key])
        keys = differs(final["eval"], again, args.tolerance)
        if keys:
            changed += 1
            print(f"{final['run']}: " + "; ".join(f"{k} {final['eval'][k]:.5f} -> {again[k]:.5f}" for k in keys), flush=True)
            if args.write:
                final["eval_first"], final["eval"] = final["eval"], again
                path.write_text(json.dumps(final, indent=2) + "\n")
    print(f"{len(paths)} runs, {changed} with a different evaluation{' (rewritten)' if args.write and changed else ''}")


if __name__ == "__main__":
    main()
