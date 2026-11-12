"""Write T5's floor arms from the finished per-layer runs: ``python scripts/derive_t5.py``.

The floors are the per-layer transcoders' median L0 in each layer, over all their seeds.
"""

import argparse
from pathlib import Path

from lsae.experiments import t5
from make_configs import write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/t5"))
    args = parser.parse_args()
    configs = t5.derived_configs(args.runs)
    if not configs:
        print("the per-layer runs have not all finished; nothing written")
        return
    floors = [term["target"] for term in configs[-1]["objective"]["terms"][1:]]
    print("floors: " + ", ".join(f"{floor:.4f}" for floor in floors))
    for config in configs:
        print("wrote", write(config, args.out))


if __name__ == "__main__":
    main()
