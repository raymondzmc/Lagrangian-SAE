"""Write stage 3b's fine-tune configs once its pilots have finished: ``python scripts/derive_finetune.py``.

Each arm's learning rate is the pilot rate with the lowest count-matched loss increase on the validation rows
(``finetune.chosen_rates``); the 24 runs go to ``configs/finetune/``.
"""

import argparse
import json
from pathlib import Path

from make_configs import write

from lsae.experiments import finetune


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/finetune"))
    args = parser.parse_args()
    pilots = [json.loads(p.read_text()) for p in sorted(args.runs.glob("ftp-*/final.json"))]
    rates = finetune.chosen_rates(pilots)
    for f in sorted(pilots, key=lambda f: f["run"]):
        print(f"{f['run']}: matched loss increase {f['eval_matched']['ce_delta']:.4f}, L0 as trained {f['eval']['l0']:.2f}")
    made = [write(config, args.out) for config in finetune.configs(rates)]
    print(f"rates {rates}; wrote {len(made)} configs to {args.out}")


if __name__ == "__main__":
    main()
