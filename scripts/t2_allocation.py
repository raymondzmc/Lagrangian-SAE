"""T2: predicted gain of a global L0 budget across layers over equal budgets.

    python scripts/t2_allocation.py points.csv --per-layer-budgets 16 64 256

``points.csv`` has the columns method, layer, l0, explained_variance: one row per
trained dictionary, with the realised L0. Prints the report's results table.
"""

import argparse
import csv
from pathlib import Path

from lsae.experiments.allocation import t2_outcome, t2_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("points", type=Path)
    parser.add_argument("--per-layer-budgets", type=float, nargs="+", default=[16, 64, 256])
    args = parser.parse_args()
    with open(args.points) as handle:
        points = [{"method": r["method"], "layer": int(r["layer"]), "l0": float(r["l0"]),
                   "explained_variance": float(r["explained_variance"])} for r in csv.DictReader(handle)]
    report = t2_report(points, args.per_layer_budgets)

    print("| Method | Layer | Points | c | beta | R2 |\n|---|---|---|---|---|---|")
    for f in report["fits"]:
        print(f"| {f['method']} | {f['layer']} | {f['points']} | {f['c']:.4f} | {f['beta']:.3f} | {f['r2']:.4f} |")
    print("\n| Method | Budget per layer | Allocation by layer | Predicted gain | Outside measured range |\n|---|---|---|---|---|")
    for r in report["rows"]:
        split = ", ".join(f"{layer}: {k:.1f}" for layer, k in r["k"].items())
        print(f"| {r['method']} | {r['per_layer_budget']:g} | {split} | {r['gain']:.2%} | "
              f"{'yes' if r['extrapolated'] else 'no'} |")
    print("\nOutcome by the reading rule:", t2_outcome([r["gain"] for r in report["rows"]]))


if __name__ == "__main__":
    main()
