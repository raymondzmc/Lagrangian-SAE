"""Write the comparison's configs once the pilots of the plan of 2026-11-16 have been read: ``python scripts/derive_dead.py``.

The tuned auxiliary setting at each budget is the pilot with the best count-matched explained variance on the
validation rows (``dead.chosen``, from each pilot's ``read-dead.json``); the ten runs go to ``configs/dead/``.
"""

import argparse
import json
from pathlib import Path

from make_configs import write

from lsae.experiments import dead


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("configs/dead"))
    args = parser.parse_args()
    reads = [json.loads(p.read_text()) for p in sorted(args.runs.glob("dl-BatchTopK+*-s0/read-dead.json"))]
    for r in sorted(reads, key=lambda r: (r["k"], r["run"])):
        print(f"{r['run']}: validation explained variance {r['val']['explained_variance']:.5f} at L0 {r['val']['l0']:.2f}, "
              f"never fire on the evaluation tokens {r['eval_never_fired']:.1%}")
    tuned = dead.chosen(reads)
    made = [write(config, args.out) for config in dead.comparison_configs(tuned)]
    print(f"tuned {({k: dead.tag(setting) for k, setting in tuned.items()})}; wrote {len(made)} configs to {args.out}")


if __name__ == "__main__":
    main()
