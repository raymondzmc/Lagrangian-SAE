"""Write the T3 configs that depend on finished runs: ``python scripts/derive_t3.py``.

After the pilots: the learned mask's nine runs. After those: the fixed-coefficient sweep
and the re-allocated top-k. Run it again whenever more runs have finished; configs already
written are rewritten with the same values.
"""

import argparse
from pathlib import Path

from lsae.experiments import t3, t3_derive
from make_configs import write


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--setting", choices=sorted(t3.SETTINGS), default="t3", help="t3: GPT-2 small; t3q: Qwen2.5-0.5B")
    parser.add_argument("--out", type=Path, help="default: configs/<setting>")
    args = parser.parse_args()
    setting = t3.SETTINGS[args.setting]
    out = args.out or Path("configs") / args.setting
    configs = t3_derive.dual_configs(args.runs, setting)
    more, notes = t3_derive.from_dual(args.runs, setting)
    if not configs:
        _, notes = t3_derive.choose_pilot(args.runs, setting)
        print("the pilots have not all finished; nothing written")
    for config in configs + more:
        print("wrote", write(config, out))
    for note in notes:
        print("note:", note)


if __name__ == "__main__":
    main()
