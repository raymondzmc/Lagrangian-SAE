"""GPU-hours and cost of a test, projected from the timing runs.

    python scripts/estimate_cost.py t1 --runs runs --queue-log logs/remote/<host>-<port>/queue.log --price 0.33

``--runs`` holds the finished ``timing-*`` runs, ``--queue-log`` the output of
``scripts/remote/queue.sh`` on the machine that ran them (for wall-clock times), and
``--price`` that machine's price per hour.
"""

import argparse
import json
from pathlib import Path

from lsae.experiments import cost

PLANS = {"t1": cost.t1_plan}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("test", choices=sorted(PLANS))
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--queue-log", type=Path, required=True)
    parser.add_argument("--price", type=float, required=True, help="dollars per GPU-hour")
    args = parser.parse_args()

    walls = cost.wall_seconds(args.queue_log.read_text())
    timings, devices = [], set()
    for name, wall in sorted(walls.items()):
        run_dir = args.runs / name
        if not name.startswith("timing-") or not (run_dir / "final.json").exists():
            continue
        timings.append(cost.read_timing(run_dir, wall))
        devices.add(json.loads((run_dir / "final.json").read_text())["environment"]["device"])
    extra = cost.aux_extra(timings)

    print(f"Timing runs on: {', '.join(sorted(devices))}\n")
    print("| kind | steps | fixed s | ms/step early | ms/step late | full run, h |")
    print("|---|---|---|---|---|---|")
    for t in timings:
        late = f"{1000 * t.late:.1f}" if t.late is not None else "n/a"
        full = cost.run_seconds(t, 37500, extra) / 3600
        print(f"| {t.kind} | {t.steps} | {t.fixed_seconds:.0f} | {1000 * t.early:.1f} | {late} | {full:.2f} |")
    print(f"\nExtra per step once latents can be dead (largest seen): {1000 * extra:.1f} ms. "
          "Runs timed for fewer steps are costed with it added.\n")

    rows, total = cost.estimate(timings, PLANS[args.test]())
    print("| arm | timed as | runs | steps | hours each | hours |")
    print("|---|---|---|---|---|---|")
    for row in rows:
        print(f"| {row['arm']} | {row['kind']} | {row['runs']} | {row['steps']} | {row['hours_each']:.2f} | {row['hours']:.1f} |")
    n_runs = sum(row["runs"] for row in rows)
    print(f"\n{args.test}: {n_runs} runs, {total:.1f} GPU-hours; at ${args.price:.3f}/h that is ${total * args.price:.2f}")


if __name__ == "__main__":
    main()
