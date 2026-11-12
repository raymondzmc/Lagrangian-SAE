"""T2: predicted gain of a global L0 budget across layers over equal budgets.

    python scripts/t2_allocation.py --runs runs --per-layer-budgets 16 64 256
    python scripts/t2_allocation.py points.csv

The points are one row per trained dictionary with its realised L0: read from the
finished T2 runs (and T1's layer-8 runs of the same seed) under ``--runs``, or from a
CSV with the columns method, layer, l0, explained_variance. A method needs at least
two budgets at every layer to be fitted; others are named and left out. Prints the
report's results table.
"""

import argparse
import csv
from pathlib import Path

from lsae.experiments import t2
from lsae.experiments.allocation import t2_outcome, t2_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("points", type=Path, nargs="?")
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--per-layer-budgets", type=float, nargs="+", default=[16, 64, 256])
    parser.add_argument("--error", choices=["fvu", "ce_delta"], default="fvu",
                        help="what is summed over layers: unexplained variance, or the spliced-loss increase (needs --runs)")
    args = parser.parse_args()
    if (args.points is None) == (args.runs is None):
        parser.error("give either a points file or --runs")
    if args.runs is not None:
        points = t2.points(args.runs)
    else:
        with open(args.points) as handle:
            points = [{"method": r["method"], "layer": int(r["layer"]), "l0": float(r["l0"]),
                       "explained_variance": float(r["explained_variance"])} for r in csv.DictReader(handle)]
    counts: dict = {}
    for p in points:
        counts.setdefault(p["method"], {}).setdefault(p["layer"], 0)
        counts[p["method"]][p["layer"]] += 1
    complete = {m for m, layers in counts.items() if set(layers) == set(t2.LAYERS) and min(layers.values()) >= 2}
    for method in sorted(set(counts) - complete):
        print(f"left out, not every layer has two budgets yet: {method} {dict(sorted(counts[method].items()))}")
    points = [p for p in points if p["method"] in complete]
    if not points:
        raise SystemExit("no method has a curve at every layer yet")
    report = t2_report(points, args.per_layer_budgets, error=args.error)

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
