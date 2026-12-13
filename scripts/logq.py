"""Query a run's raw metrics (plans/archive/2026-11-27-improvement-loop.md): one logged quantity as a table of at most 40
rows, in the digest's names and units.

    python scripts/logq.py --run <id> --metric kept_change_from_previous_log --layers 20-27 --steps 0-600
    python scripts/logq.py --run <id> --run <other id> --metric validation_kl        (whole model, a column per run)
    python scripts/logq.py --list                                                    (the quantities)
"""

import argparse
from pathlib import Path

from lsae.ops import digest
from lsae.training.probe import SCHEMA

ROOT = Path(__file__).resolve().parents[1]


def span(text: str | None) -> tuple[int, int] | None:
    if text is None:
        return None
    low, _, high = text.partition("-")
    return int(low), int(high or low)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", action="append", default=[])
    parser.add_argument("--metric")
    parser.add_argument("--layers", help="for example 20-27; without it, the whole model")
    parser.add_argument("--steps", help="for example 0-600")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        print("\n".join(SCHEMA))
        return
    if not args.run or not args.metric:
        raise SystemExit("give --run and --metric (or --list)")
    runs = [Path(r) if Path(r).exists() else ROOT / "runs" / r for r in args.run]
    print(digest.query(runs, args.metric, span(args.layers), span(args.steps)), end="")


if __name__ == "__main__":
    main()
