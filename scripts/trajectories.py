"""A logged quantity over training, for the runs whose names match: ``python scripts/trajectories.py 't1-A-k16-s*' l0 l0/coef``.

One table per quantity, one row per run, one column per share of the way through training.
With ``--mean``, one more row with the mean over the runs. Read from ``metrics.jsonl``.
"""

import argparse
import json
import statistics
from pathlib import Path

from lsae.experiments.reading import at_fractions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pattern")
    parser.add_argument("keys", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--at", type=float, nargs="+", default=[0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0])
    parser.add_argument("--digits", type=int, default=3)
    parser.add_argument("--mean", action="store_true")
    args = parser.parse_args()
    logs = {path.parent.name: [json.loads(line) for line in path.read_text().splitlines()]
            for path in sorted(args.runs.glob(f"{args.pattern}/metrics.jsonl"))}
    if not logs:
        print(f"no run matches {args.pattern} in {args.runs}")
        return

    def cell(value) -> str:
        return "n/a" if value is None else f"{value:.{args.digits}f}"

    for key in args.keys:
        print(f"\n{key}\n\n| Run | " + " | ".join(f"{fraction:.0%}" for fraction in args.at) + " |\n|---|" + "---|" * len(args.at))
        table = {name: at_fractions(rows, key, args.at) for name, rows in logs.items()}
        for name, values in table.items():
            print(f"| {name} | " + " | ".join(cell(v) for v in values) + " |")
        if args.mean and len(table) > 1:
            columns = [[v for v in column if v is not None] for column in zip(*table.values())]
            print("| mean | " + " | ".join(cell(statistics.fmean(c) if c else None) for c in columns) + " |")


if __name__ == "__main__":
    main()
