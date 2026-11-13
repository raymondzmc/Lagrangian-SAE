"""Write the screen's configs that depend on finished runs: ``python scripts/derive_screen.py``.

- ``fvu``: the arm whose constraint is on the reconstruction error. Its target at each budget
  is the unexplained variance the finished BatchTopK runs train to at that budget.
"""

import argparse
from pathlib import Path

from make_configs import write

from lsae.experiments import screen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/screen-derived"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[screen.SCREEN_SEED])
    args = parser.parse_args()
    for k in screen.KS:
        target = screen.fvu_target(args.runs, k)
        for seed in args.seeds:
            path = write(screen.config("fvu", k, seed, fvu_target=target), args.out)
            print(f"{path}: error target {target:.4f}")


if __name__ == "__main__":
    main()
