"""Write the improvement loop's configs (plans/2026-11-27-improvement-loop.md): ``python scripts/derive_improve.py <what>``.

``check``: the full-size check (100 steps of three arms with the probe) -> configs/improve-check/
``round1``: the diagnosis -> configs/improve-r1/
``round2``: selections that start at magnitude ranking, the joint arm retuned, twice the steps -> configs/improve-r2/
``setup1``: Amendment 1, part B, first wave (noise, batch level, the mask's rate, the bypass check) -> configs/improve-b1/
``curves``: part B4, both arms at three rates and three budgets on the extended token file (8 contexts an update, the
thresholds at 0.1, as wave 1 chose), and B3's further run of the larger batch -> configs/improve-b4/
Configs already written are left as they are.
"""

import argparse
from pathlib import Path

from make_configs import write

from lsae.experiments import improve

WHAT = {"check": ("configs/improve-check", lambda runs: improve.timing_configs()),
        "round1": ("configs/improve-r1", lambda runs: improve.round1_configs(runs)),
        "round2": ("configs/improve-r2", lambda runs: improve.round2_configs(runs)),
        "check2": ("configs/improve-check2", lambda runs: improve.check2_configs(runs)),
        "setup1": ("configs/improve-b1", lambda runs: improve.setup_wave1()),
        "curves": ("configs/improve-b4", lambda runs: improve.curves_configs(1, 0.1) + [improve.level_check_config()])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=sorted(WHAT))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    folder, build = WHAT[args.what]
    configs = build(args.runs)
    new = [c for c in configs if not (Path(folder) / f"{c['run']['name']}.yaml").exists()]
    for c in new:
        write(c, Path(folder))
    print(f"{len(configs)} configs; {len(new)} new written to {folder}")
    for c in configs:
        print(" ", c["run"]["name"])


if __name__ == "__main__":
    main()
