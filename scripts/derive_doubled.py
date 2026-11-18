"""The plan of 2026-11-17's convergence rule: ``python scripts/derive_doubled.py [--realloc]``.

Finds the cells whose learned runs' validation KL moved by more than 1% over the last tenth of training
(``neurons.doubled_cells``) and writes, for each, every trained arm with twice the steps under the names ``ngl-...`` and
``nql-...`` (``neurons.doubled_configs``) to ``configs/neurons-doubled/``. The corrections on the learned mask start
from the doubled learned runs, so they are written into ``configs/neurons-doubled-after/`` to run once those are in.
With ``--realloc``, re-allocated top-k from the doubled learned runs goes there too.
"""

import argparse
from pathlib import Path

from make_configs import write

from lsae.experiments import neurons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--realloc", action="store_true")
    args = parser.parse_args()
    finals = [f for name, f in neurons.finals_by_name(args.runs).items() if name.split("-")[0] in ("ng", "nq", "ngl", "nql")]
    cells = neurons.doubled_cells([f for f in finals if neurons.key(f)[0] in ("ng", "nq")])
    print(f"doubled cells: {sorted(cells)}")
    first, after = Path("configs/neurons-doubled"), Path("configs/neurons-doubled-after")
    for c in neurons.doubled_configs(finals, cells):
        write(c, after if c["run"]["arm"] == "M-dual+rcorr" else first)
    if args.realloc:
        for c in neurons.doubled_realloc_configs(finals, cells):
            write(c, after)
    for d in (first, after):
        print(f"{d}: {len(list(d.glob('*.yaml'))) if d.exists() else 0} configs")


if __name__ == "__main__":
    main()
