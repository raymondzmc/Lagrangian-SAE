"""Write the T3 configs that depend on finished runs: ``python scripts/derive_t3.py``.

After the pilots: the learned mask's nine runs. After those: the fixed-coefficient sweep
and the re-allocated top-k. Run it again whenever more runs have finished; configs already
written are rewritten with the same values.
"""

import argparse
from pathlib import Path

from lsae.experiments import t3_derive
from make_configs import write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/t3"))
    args = parser.parse_args()
    configs = t3_derive.dual_configs(args.runs)
    more, notes = t3_derive.from_dual(args.runs)
    if not configs:
        _, notes = t3_derive.choose_pilot(args.runs)
        print("the pilots have not all finished; nothing written")
    for config in configs + more:
        print("wrote", write(config, args.out))
    for note in notes:
        print("note:", note)


if __name__ == "__main__":
    main()
