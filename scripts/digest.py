"""The improvement loop's digests, glossary and index (plans/archive/2026-11-27-improvement-loop.md):

    python scripts/digest.py runs/<id> ...            -> digest.md and plots/ in each run (checked against the raw file)
    python scripts/digest.py schema                   -> runs/SCHEMA.md
    python scripts/digest.py index runs/<id> --verdict keep|discard|inconclusive|baseline|reference   -> a line of runs/INDEX.md
    python scripts/digest.py review runs/<id> ...     -> the cross-run table (one row per run), printed

A digest holds validation numbers only. It is rebuilt from the run's files every time, so it can be made again
after hypothesis.md changes; the check at the end recomputes three of its numbers from metrics.parquet and fails
loudly if the text does not carry them.
"""

import argparse
from pathlib import Path

from lsae.ops import digest

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", nargs="+", help="run folders, or 'schema', or 'index' followed by run folders")
    parser.add_argument("--verdict", choices=("keep", "discard", "inconclusive", "baseline", "reference"))
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args()
    if args.what == ["schema"]:
        (ROOT / "runs" / "SCHEMA.md").write_text(digest.schema_text())
        print("runs/SCHEMA.md written")
        return
    if args.what[0] == "index":
        if args.verdict is None:
            raise SystemExit("index needs --verdict")
        for run in args.what[1:]:
            print(digest.add_to_index(run, args.verdict, ROOT / "runs" / "INDEX.md"))
        return
    if args.what[0] == "review":
        print(digest.review(args.what[1:]), end="")
        return
    for run in args.what:
        text = digest.build(run)
        (Path(run) / "digest.md").write_text(text)
        made = [] if args.no_plots else digest.plots(run)
        print(f"{run}: digest.md ({len(text.splitlines())} lines), {len(made)} plots")


if __name__ == "__main__":
    main()
