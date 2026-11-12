"""Write T4's multiplier arm once its candidate steps have all finished: ``python scripts/derive_t4.py``."""

import argparse
from pathlib import Path

from lsae.experiments import t4_derive
from make_configs import write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/t4"))
    args = parser.parse_args()
    chosen, notes = t4_derive.choose_step(args.runs)
    if not notes:
        print("the candidate steps have not all finished; nothing written")
    for config in t4_derive.dual_configs(args.runs):
        print("wrote", write(config, args.out))
    for note in notes:
        print("note:", note)


if __name__ == "__main__":
    main()
