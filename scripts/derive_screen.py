"""Write the screen's configs that depend on finished runs: ``python scripts/derive_screen.py fvu`` or ``stage2``.

- ``fvu``: the arm whose constraint is on the reconstruction error. Its target at each budget
  is the unexplained variance the finished BatchTopK runs train to at that budget.
- ``stage2``: the arms stage 1 sends on by rule 3 (``screen.advancing``), at the longer length
  and on three seeds. ``--also`` adds arms by name; the report says why each was added.
"""

import argparse
import json
from pathlib import Path

from make_configs import write

from lsae.experiments import screen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["fvu", "stage2"])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[screen.SCREEN_SEED])
    parser.add_argument("--also", nargs="*", default=[])
    args = parser.parse_args()
    if args.what == "fvu":
        for k in screen.KS:
            target = screen.fvu_target(args.runs, k)
            for seed in args.seeds:
                path = write(screen.config("fvu", k, seed, fvu_target=target), args.out or Path("configs/screen-derived"))
                print(f"{path}: error target {target:.4f}")
        return
    finals = [json.loads(p.read_text()) for p in sorted(args.runs.glob("sc-*/final.json"))]
    arms = screen.advancing([f for f in finals if f.get("test") == "screen"])
    print(f"stage 1 sends on: {', '.join(arms) or 'none'}; added by name: {', '.join(args.also) or 'none'}")
    for config in screen.stage2_configs(arms + [a for a in args.also if a not in arms]):
        write(config, args.out or Path("configs/screen-2"))


if __name__ == "__main__":
    main()
