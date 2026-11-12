"""Write the T1 configs that depend on finished runs: ``python scripts/derive_configs.py``.

Reads ``runs/`` and writes arm B and D configs for every finished arm A run, and arm E
configs once the three pilots of a budget have finished. Prints the notes that belong
in the report (multiplier at its cap or at zero, which pilot was chosen).
"""

import argparse
from pathlib import Path

from lsae.experiments import derive
from make_configs import write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/t1"))
    args = parser.parse_args()
    configs, notes = derive.from_runs(args.runs)
    for config in configs:
        print("wrote", write(config, args.out))
    for note in notes:
        print("note:", note)
    if not configs:
        print("nothing to derive yet: no finished arm A run or complete pilot set in", args.runs)


if __name__ == "__main__":
    main()
