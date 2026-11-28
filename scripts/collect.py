"""Collect a batch of rented machines without a session to watch them. Started detached, from the repository root:

    source scripts/load_env.sh
    nohup caffeinate -i .venv/bin/python scripts/collect.py <label> [--read '<command>' --read-output <file>] \
        [--allow-failed] > logs/collect-<label>.log 2>&1 &

Every ``--pause`` seconds (600), for each machine with the label whose queue has finished: run the read on the machine
if one was given, fetch its results, logs and checkpoints, and destroy it only when every run it was given has its
``final.json``, its ``checkpoint.pt`` and the read's output file here (``lsae.ops.collect.missing``). A machine that
lacks something is left to its own deadline and reported on a line starting ALERT; its checkpoints have been
fetched by then. A machine that cannot be reached is tried again at the next look. Stops when no machine with the
label is live. ``--allow-failed``: a run that failed on the machine does not hold the machine (a timing pilot whose
first config is expected to run out of memory). ``LSAE_DRY=1`` prints every command instead of running it.

The laptop has to stay on and awake until this stops: a machine's deadline protects the bill, not the results.
"""

import argparse
import json
import subprocess
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import fleet as cli  # noqa: E402  the fleet script: its ledger, ssh and the report it asks a machine for

from lsae.ops import collect, fleet  # noqa: E402

PYTHON = str(cli.ROOT / ".venv/bin/python")
SAVE_MINUTES = 40
FLEET = [PYTHON, str(cli.ROOT / "scripts/fleet.py")]


def stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def replace(m: dict, minutes_left: float, replaced: set, dry: bool) -> None:
    """Put a lost queue on one new machine, once: rent, wait, contact, launch, from the commit the lost one ran. A
    one-command machine, a queue already replaced once, or a HEAD that has moved on is left to a person."""
    queue = frozenset(m["configs"])
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=cli.ROOT).stdout.strip()
    plan = collect.replacement_plan(m["configs"], cli.ROOT, minutes=max(120, round(minutes_left)))
    if plan is None or queue in replaced or head != m.get("commit"):
        why = "it ran one command" if plan is None else "its queue was already replaced once" if queue in replaced else "HEAD has moved on"
        print(f"{stamp()} ALERT {m['id']}: not replaced ({why}); its runs need a person: {' '.join(m['configs'])}", flush=True)
        return
    replaced.add(queue)
    path = cli.ROOT / "fleet" / f"replace-{m['id']}.json"
    path.write_text(json.dumps(plan, indent=1) + "\n")
    label = m["label"]
    for command in (["rent", "--count", "1", "--minutes", str(plan["minutes"]), "--label", label], ["wait"], ["contact"],
                    ["launch", str(path.relative_to(cli.ROOT)), "--label", label]):
        collect.act(FLEET + command, dry, 1200)
    print(f"{stamp()} {m['id']}: its queue of {len(m['configs'])} was put on a new machine labelled {label}", flush=True)


def one_look(args, dry: bool, alerted: set, saved: set, replaced: set) -> bool:
    """One pass over the label's machines; True when the collector should stop."""
    machines = [m for m in cli.ledger().live() if m["label"] == args.label]
    if not machines:
        print(f"{stamp()} stopping: no machine labelled {args.label} is live", flush=True)
        return True
    for m in sorted(machines, key=lambda m: m["id"]):
        if m["id"] in alerted or m["state"] not in ("working", "finished"):
            continue
        report = cli.ssh(m, cli.REPORT)
        if report.returncode != 0:
            print(f"{stamp()} {m['id']}: not reached; trying again at the next look", flush=True)
            continue
        state = fleet.job_state(report.stdout)
        if collect.decide(state["finished"], state["failed"], state["stage"], []) == "wait":
            left = cli.minutes_left(m)
            if collect.stuck(state["stage"], m.get("launched"), time.time()):
                print(f"{stamp()} ALERT {m['id']}: still at {state['stage']} {(time.time() - m['launched']) / 60:.0f} min after launch; dropped", flush=True)
                collect.act(FLEET + ["drop", str(m["id"]), "--bad", f"stuck at {state['stage']} in set-up"], dry, 300)
                replace(m, left, replaced, dry)
                continue
            print(f"{stamp()} {m['id']}: {state['stage']} {len(state['done'])}/{len(m['configs'])} done, {left:.0f} min to its deadline", flush=True)
            if left < SAVE_MINUTES and m["id"] not in saved:  # bring back what is finished before the deadline takes it
                print(f"{stamp()} ALERT {m['id']}: {left:.0f} min to its deadline with its queue unfinished; fetching what is done", flush=True)
                collect.act(FLEET + ["fetch", str(m["id"]), "--checkpoints"], dry, 1800)
                saved.add(m["id"])
            continue
        if not state["finished"]:  # set-up failed: no run started, nothing to fetch
            print(f"{stamp()} ALERT {m['id']}: set-up failed at {state['failed']}; destroyed, its runs need another machine", flush=True)
            collect.act(FLEET + ["drop", str(m["id"]), "--bad", f"set-up failed at {state['failed']}"], dry, 300)
            replace(m, cli.minutes_left(m), replaced, dry)
            continue
        print(f"{stamp()} {m['id']}: finished, {len(state['done'])}/{len(m['configs'])} done, failed {state['failed']}", flush=True)
        if args.read and state["finished"]:
            command = f"cd {cli.WORKDIR} && source scripts/remote/threads.sh && {args.read} > logs/read.log 2>&1; echo read exit $?; tail -2 logs/read.log"
            collect.act(FLEET + ["run", str(m["id"]), command, "--timeout", str(args.read_timeout)], dry, args.read_timeout + 60)
        if args.checkpoints == "required":
            fetched = collect.act(FLEET + ["fetch", str(m["id"]), "--checkpoints"], dry, 1800) == 0
        else:
            # results first, in seconds; then the checkpoints for a limited time, and their failure holds nothing
            # (28 Nov: two hosts' uploads timed out after 30 minutes each with five finished machines waiting)
            fetched = collect.act(FLEET + ["fetch", str(m["id"])], dry, 600) == 0
            if args.checkpoints == "optional" and fetched:
                try:
                    collect.act(FLEET + ["fetch", str(m["id"]), "--checkpoints"], dry, args.checkpoint_seconds)
                except Exception as error:  # noqa: BLE001 - a timeout here must not stop the collector
                    print(f"  {m['id']}: checkpoints not fetched in {args.checkpoint_seconds} s ({type(error).__name__})", flush=True)
        lacking = collect.missing(cli.ROOT / "runs", m["configs"], state["failed"], args.read_output, args.allow_failed,
                                  m.get("expect", []), cli.ROOT, checkpoints=args.checkpoints == "required")
        if not fetched:
            lacking.append("the fetch failed or was refused (a run here may differ from the machine's)")
        if collect.decide(True, state["failed"], state["stage"], lacking, fetched) == "keep" and not dry:
            alerted.add(m["id"])
            print(f"{stamp()} ALERT {m['id']} is kept until its deadline: {'; '.join(lacking)}", flush=True)
            continue
        force = ["--force"] if state["failed"] else []  # the fleet's own check asks for every run; ours has passed
        collect.act(FLEET + ["destroy", str(m["id"])] + force, dry, 300)
    if dry:
        return True
    if all(m["id"] in alerted for m in machines):
        print(f"{stamp()} stopping: every machine left needs a person", flush=True)
        return True
    return False



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label")
    parser.add_argument("--read", help="a command run in the repository on each finished machine before fetching")
    parser.add_argument("--read-output", help="the file that command writes into each run's directory")
    parser.add_argument("--allow-failed", action="store_true")
    parser.add_argument("--pause", type=int, default=600)
    parser.add_argument("--read-timeout", type=int, default=3600)
    parser.add_argument("--checkpoints", choices=("required", "optional", "none"), default="required",
                        help="optional: results are fetched first and checkpoints for --checkpoint-seconds at most; none: results only")
    parser.add_argument("--checkpoint-seconds", type=int, default=600)
    args = parser.parse_args()
    dry = os.environ.get("LSAE_DRY") == "1"
    if not dry:
        try:  # a session of its own, so that the end of the session that started it does not take it down (seen 18 Nov)
            os.setsid()
        except OSError:
            pass  # already a session leader
    alerted: set[int] = set()
    saved: set[int] = set()
    replaced: set[frozenset] = set()  # queues already given a second machine: a second set-up failure stops there
    while True:
        # an error on the laptop's side (a full disk ended every collector on 24 Nov) is reported and the look repeated
        if collect.keep_trying(lambda: one_look(args, dry, alerted, saved, replaced), pause=args.pause,
                               report=lambda line: print(f"{stamp()} {line}", flush=True)):
            return
        time.sleep(args.pause)


if __name__ == "__main__":
    main()
