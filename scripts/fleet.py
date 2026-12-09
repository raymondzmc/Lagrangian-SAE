"""Run configs on several rented vast.ai machines. One subcommand per step; the ledger is fleet/ledger.json.

    source scripts/load_env.sh
    python scripts/fleet.py plan --machines 8 --out fleet/w1.json configs/t1/t1-A-*.yaml ...
    python scripts/fleet.py rent --count 8 --minutes 340 --label t1-w1
    python scripts/fleet.py wait
    python scripts/fleet.py contact
    python scripts/fleet.py launch fleet/w1.json
    python scripts/fleet.py status            # one line per machine
    python scripts/fleet.py fetch [--checkpoints]
    python scripts/fleet.py destroy --finished
    python scripts/fleet.py drop <id> --bad "reason"
    python scripts/fleet.py run <id> '<command on the machine>'

Read .claude/skills/vast-machines before using it. Nothing here prints a key: replies from
the client are reduced to named fields.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from lsae.config import RunConfig
from lsae.experiments import cost
from lsae.ops import fleet

ROOT = Path(__file__).resolve().parents[1]
FLEET = ROOT / "fleet"
VASTAI = str(ROOT / ".venv" / "bin" / "vastai")
WORKDIR = "/workspace/lsae"


def ledger() -> fleet.Ledger:
    return fleet.Ledger(FLEET / "ledger.json")


def vast(*args: str, raw: bool = True):
    """The client's reply as parsed JSON, or its text when ``raw`` is off; None if it cannot be parsed."""
    if not os.environ.get("VAST_API_KEY"):
        sys.exit("VAST_API_KEY is not set: source scripts/load_env.sh first")
    command = [VASTAI, *args] + (["--raw"] if raw else [])
    out = subprocess.run(command, capture_output=True, text=True, cwd=ROOT,
                         env={**os.environ, "VASTAI_NO_UPDATE_CHECK": "1"}).stdout
    if not raw:
        return out
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def ssh_config(machine: dict) -> Path:
    path = FLEET / "ssh" / f"{machine['id']}.cfg"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"Host *\n  UserKnownHostsFile {path.with_suffix('.known_hosts')}\n  StrictHostKeyChecking accept-new\n"
                    "  BatchMode yes\n  ConnectTimeout 15\n  ServerAliveInterval 15\n  ServerAliveCountMax 4\n  LogLevel ERROR\n")
    return path


def ssh(machine: dict, command: str, timeout: int = 90) -> subprocess.CompletedProcess:
    args = ["ssh", "-F", str(ssh_config(machine)), "-p", str(machine["port"]), f"root@{machine['host']}", command]
    try:
        return subprocess.run(args, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=timeout)
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 255, "", "ssh timed out")


def instances() -> list[dict] | None:
    reply = vast("show", "instances")
    if isinstance(reply, dict):
        reply = reply.get("instances")
    return reply if isinstance(reply, list) else None


def minutes_left(machine: dict) -> float:
    return machine["minutes"] - (time.time() - machine["created"]) / 60


# ----------------------------------------------------------------------------- plan


def _timings() -> list:
    """Timing runs under runs/, with the wall-clock times of whichever fetched queue log names them."""
    walls = {}
    for log in sorted((ROOT / "logs" / "remote").glob("*/queue.log")):
        walls.update(cost.wall_seconds(log.read_text()))
    return [cost.read_timing(ROOT / "runs" / name, wall) for name, wall in sorted(walls.items())
            if name.startswith("timing-") and (ROOT / "runs" / name / "final.json").exists()]


def cmd_plan(args) -> None:
    timings = _timings()
    by_kind = {t.kind: t for t in timings}
    extra = cost.aux_extra(timings)
    runs = []
    for path in args.configs:
        cfg = RunConfig.model_validate(yaml.safe_load(Path(path).read_text()))
        if (ROOT / "runs" / cfg.run.name / "final.json").exists():
            print(f"already finished here, left out: {cfg.run.name}")
            continue
        if cfg.trainable.kind == "neuron_mask" and cfg.run.test in ("ng", "nq", "nq15", "ngl", "nql", "nq15l", "nq06", "nq17"):
            from lsae.experiments import neurons  # the plan of 2026-11-17's masks, timed from T3's runs
            runs.append((str(path), neurons.run_hours(cfg)))
            continue
        kind = args.kind or cost.kind_of(cfg.run.arm)
        runs.append((str(path), cost.run_seconds(by_kind[kind], cfg.n_steps, extra) / 3600))
    queues = fleet.split(runs, args.machines)
    longest = max(sum(h for _, h in q) for q in queues)
    minutes = fleet.deadline_minutes(longest, args.slack_hours)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"minutes": minutes, "queues": [[p for p, _ in q] for q in queues]}, indent=1) + "\n")
    total = sum(h for _, h in runs)
    print(f"{len(runs)} runs, {total:.1f} GPU-hours, on {len(queues)} machines; longest queue {longest:.1f} h; "
          f"deadline {minutes} minutes; written to {args.out}")
    for i, q in enumerate(queues):
        print(f"  {i}: {sum(h for _, h in q):.2f} h  " + " ".join(Path(p).stem for p, _ in q))


# ----------------------------------------------------------------------------- rent


def cmd_rent(args) -> None:
    import shutil

    from lsae.ops import collect
    free = shutil.disk_usage(ROOT).free
    if not collect.enough_space(free):
        print(f"not renting: {free / 2**30:.1f} GB free here, {collect.NEEDED_GB} needed to bring a wave's results back")
        raise SystemExit(1)
    book = ledger()
    rented, attempts = 0, 0
    while rented < args.count and attempts < args.count + 4:
        attempts += 1
        days = max(1.0, args.minutes / 1440 * 1.5)  # the host's offer must outlast the deadline
        search = fleet.SEARCH.replace("gpu_name=RTX_4090", f"gpu_name={args.gpu}").replace("disk_space>=40", f"disk_space>={args.disk}")
        if args.bandwidth_price != 0.02:      # a host that charges more a GB (e.g. the only 80 GB cards free): say so on purpose
            search = search.replace("inet_down_cost<=0.02 inet_up_cost<=0.02", f"inet_down_cost<={args.bandwidth_price} inet_up_cost<={args.bandwidth_price}")
        offers = vast("search", "offers", f"{search} dph_total<={args.max_price} duration>={days:.2f}",
                      "--storage", str(args.disk), "-o", "dph_total", "--limit", "60")
        if not isinstance(offers, list):
            print("search reply was not a list; stopping")
            break
        taken = book.bad_machines() | {m["machine_id"] for m in book.live()}
        picked = fleet.pick_offers(offers, 1, args.max_price, taken, book.bad_hosts())
        if not picked:
            print(f"no offer at or under ${args.max_price}/h on a machine not already used ({len(offers)} offers seen)")
            break
        o = picked[0]
        reply = vast("create", "instance", str(o["id"]), "--image", fleet.IMAGE, "--disk", str(args.disk), "--ssh", "--direct",
                     "--onstart", "scripts/remote/onstart.sh", "--env", f"-e LSAE_MAX_MINUTES={args.minutes}",
                     "--label", args.label, "--cancel-unavail")
        if isinstance(reply, dict) and reply.get("success") and reply.get("new_contract"):
            book.add({"id": int(reply["new_contract"]), "machine_id": o["machine_id"], "host_id": o.get("host_id"),
                      "label": args.label, "gpu_expect": "4090" if args.gpu == "RTX_4090" else args.gpu.split()[0].split("_")[0],
                      "dph": o["dph_total"], "geo": o.get("geolocation"), "created": time.time(),
                      "minutes": args.minutes, "state": "created", "configs": [], "commit": None,
                      "host": None, "port": None})
            rented += 1
            print(f"rented {reply['new_contract']}: machine {o['machine_id']}, ${o['dph_total']:.3f}/h, "
                  f"{o.get('geolocation')}, listed {o.get('inet_down', 0):.0f} Mb/s")
        else:
            shown = {k: reply.get(k) for k in ("error", "msg")} if isinstance(reply, dict) else "unreadable reply"
            print(f"create failed for offer {o['id']} (machine {o['machine_id']}): {shown}")
            book.mark_bad(o["machine_id"], "create failed (stale offer?)")
    print(f"{rented} rented; {len(book.live())} live in the ledger")


# ----------------------------------------------------------------------------- wait, contact


def cmd_wait(args) -> None:
    book = ledger()
    end = time.time() + args.seconds
    while True:
        pending = [m for m in book.live() if m["state"] == "created"]
        if not pending:
            break
        for m in pending:
            reply = vast("show", "instance", str(m["id"]))
            if isinstance(reply, dict) and "instances" in reply:
                reply = reply["instances"]
            status = reply.get("actual_status") if isinstance(reply, dict) else "unreadable"
            if status == "running":
                book.update(m["id"], state="running")
                print(f"{m['id']} running after {(time.time() - m['created']) / 60:.1f} min")
            elif status in ("exited", "unknown", "offline"):
                book.update(m["id"], state="stuck")
                print(f"{m['id']} is {status}: drop it")
        if time.time() > end:
            for m in [m for m in book.live() if m["state"] == "created"]:
                print(f"{m['id']} still not running after {args.seconds} s: drop it")
            break
        time.sleep(10)


CONTACT = ("cat /root/lsae-deadline.log; echo ---; pgrep -a -x sleep | head -3; echo ---; "
           "nvidia-smi --query-gpu=name,memory.used --format=csv,noheader; echo ---; "
           "cat /sys/fs/cgroup/cpu.max 2> /dev/null || echo no-quota-file")


def cmd_contact(args) -> None:
    book = ledger()
    for m in [m for m in book.live() if m["state"] == "running"]:
        try:
            host, port = fleet.parse_ssh_url(vast("ssh-url", str(m["id"]), raw=False))
        except ValueError as error:
            print(f"{m['id']}: {error}")
            continue
        book.update(m["id"], host=host, port=port)
        m = book.get(m["id"])
        result = None
        for _ in range(12):
            result = ssh(m, CONTACT, timeout=40)
            if result.returncode == 0:
                break
            time.sleep(10)
        if result is None or result.returncode != 0:
            print(f"{m['id']}: no ssh after two minutes ({(result.stderr or '').strip()[:80]}): drop it")
            continue
        deadline, sleeper, gpu, quota = (part.strip() for part in (result.stdout.split("---") + [""] * 4)[:4])
        problems = []
        if "deadline armed" not in deadline:
            problems.append(f"deadline: {deadline[:80] or 'no log'}")
        if "sleep" not in sleeper:
            problems.append("no sleeper process")
        if m.get("gpu_expect", "4090") not in gpu:
            problems.append(f"gpu: {gpu[:60]}")
        if problems:
            print(f"{m['id']}: NOT READY: {'; '.join(problems)}")
        else:
            book.update(m["id"], state="ready")
            print(f"{m['id']}: ready at {host}:{port} | {gpu} | cpu quota {quota} | {minutes_left(m):.0f} min to its deadline")


# ----------------------------------------------------------------------------- launch


def cmd_launch_script(args) -> None:
    """Ship HEAD to the one ready machine with the label, send ``--send`` paths, and run ``--command`` there in place of
    a queue; the collector destroys it only once every ``--expect`` path is on the laptop."""
    book = ledger()
    ready = [m for m in book.live() if m["state"] == "ready" and m["label"] == args.label]
    if len(ready) != 1:
        print(f"need exactly one ready machine labelled {args.label}; found {len(ready)}")
        return
    m = ready[0]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    shipped = subprocess.run(["bash", "scripts/remote/ship.sh", str(m["port"]), m["host"]], capture_output=True,
                             text=True, cwd=ROOT, env={**os.environ, "LSAE_SSH_OPTIONS": f"-F {ssh_config(m)}"})
    if shipped.returncode != 0:
        print(f"{m['id']}: ship failed: {shipped.stderr.strip()[:200]}")
        return
    command = ROOT / "fleet" / f"command-{args.label}.sh"
    command.write_text(args.command + "\n")
    send = [path for item in args.send for path in item.split()]  # a list passed as one word (zsh does not split) is split here
    files = [str(command.relative_to(ROOT))] + send
    sent = subprocess.run(f"COPYFILE_DISABLE=1 tar --no-xattrs -czf - {' '.join(repr(f) for f in files)} | ssh -F {ssh_config(m)} "
                          f"-p {m['port']} root@{m['host']} \"tar -C {WORKDIR} -xzf - --no-same-owner\"",
                          shell=True, capture_output=True, text=True, cwd=ROOT, timeout=1800)
    if sent.returncode != 0:
        print(f"{m['id']}: files not sent: {sent.stderr.strip()[:200]}")
        return
    started = ssh(m, f"cd {WORKDIR} || exit 1; mkdir -p logs; nohup bash scripts/remote/script.sh {command.relative_to(ROOT)} "
                     f"> logs/preflight.log 2>&1 < /dev/null &")
    if started.returncode != 0:
        print(f"{m['id']}: launch failed: {started.stderr.strip()[:200]}")
        return
    expect = [path for item in args.expect for path in item.split()]
    book.update(m["id"], state="working", commit=commit, configs=[], expect=expect, launched=time.time())
    print(f"{m['id']}: {commit[:7]} shipped, running {args.command[:80]}; expects {len(args.expect)} files")


def cmd_guard(args) -> None:
    spent = fleet.spend(ledger().data["machines"], args.prefix, time.time())
    ok = fleet.within_cap(spent, args.hours, args.price, args.cap)
    print(f"{args.prefix}: spent ${spent:.2f} of ${args.cap:.2f}; {args.hours:.1f} GPU-hours more comes to about "
          f"${spent + args.hours * args.price * 1.25:.2f}: {'within the cap' if ok else 'REFUSED, it would pass the cap'}")
    if not ok:
        raise SystemExit(1)


def cmd_launch(args) -> None:
    book = ledger()
    plan = json.loads(Path(args.plan).read_text())
    ready = sorted((m for m in book.live() if m["state"] == "ready"), key=lambda m: m["id"])
    assigned = {name for m in book.live() for name in m["configs"]}
    queues = [q for q in plan["queues"] if not all(Path(p).stem in assigned for p in q)]
    source = Path(args.source).resolve() if args.source else ROOT  # the checkout whose commit is shipped
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=source).stdout.strip()
    if args.label:
        ready = [m for m in ready if m["label"] == args.label]
    for m, queue in zip(ready, queues):
        shipped = subprocess.run(["bash", "scripts/remote/ship.sh", str(m["port"]), m["host"]], capture_output=True,
                                 text=True, cwd=source, env={**os.environ, "LSAE_SSH_OPTIONS": f"-F {ssh_config(m)}"})
        if shipped.returncode != 0:
            print(f"{m['id']}: ship failed: {shipped.stderr.strip()[:200]}")
            continue
        job = "preflight.sh"
        files = []
        if args.job == "screen":  # small runs, several at a time; their token files go up from here (screen.sh says why)
            job = f"screen.sh {args.parallel}"
            files = sorted({yaml.safe_load((source / p).read_text())["data"]["token_file"] for p in queue})
            files += [str(Path(f).with_suffix(".json")) for f in files]
        # a run that starts from another run's checkpoint needs it there, under starts/ (a hard link to the
        # finished run's own checkpoint is made here); one already on the machine is left alone
        # (the same for a run whose probe compares its kept set with another run's: ``log.probe.reference``)
        loaded = [yaml.safe_load((source / p).read_text()) for p in queue]
        starts = sorted({str(Path(start) / "checkpoint.pt") for c in loaded
                         for start in (c["run"].get("init_from"), ((c.get("log") or {}).get("probe") or {}).get("reference"))
                         if start})
        have = set(ssh(m, f"cd {WORKDIR} 2> /dev/null && ls {' '.join(starts)} 2> /dev/null").stdout.split()) if starts else set()
        for start in starts:
            copy, original = ROOT / start, ROOT / "runs" / Path(start).parent.name / "checkpoint.pt"
            if not copy.exists() and original.exists():
                copy.parent.mkdir(parents=True, exist_ok=True)
                os.link(original, copy)
        missing = [f for f in starts if not (ROOT / f).exists()]
        if missing:
            print(f"{m['id']}: not launched, start checkpoints missing here: {missing[:3]}")
            continue
        files += [f"'{f}'" for f in starts if f not in have]
        if files:
            sent = subprocess.run(f"COPYFILE_DISABLE=1 tar --no-xattrs -czf - {' '.join(files)} | ssh -F {ssh_config(m)} "
                                  f"-p {m['port']} root@{m['host']} \"tar -C {WORKDIR} -xzf - --no-same-owner\"",
                                  shell=True, capture_output=True, text=True, cwd=ROOT, timeout=1800)
            if sent.returncode != 0:
                print(f"{m['id']}: token files not sent: {sent.stderr.strip()[:200]}")
                continue
        started = ssh(m, f"cd {WORKDIR} || exit 1; mkdir -p logs; nohup bash scripts/remote/{job} "
                         f"{' '.join(queue)} > logs/preflight.log 2>&1 < /dev/null &")
        if started.returncode != 0:
            print(f"{m['id']}: launch failed: {started.stderr.strip()[:200]}")
            continue
        book.update(m["id"], state="working", commit=commit, configs=[Path(p).stem for p in queue], launched=time.time())
        print(f"{m['id']}: {commit[:7]} shipped, {len(queue)} runs started: {' '.join(Path(p).stem for p in queue)}")
    left = len(queues) - len(ready)
    if left > 0:
        print(f"{left} queues have no machine yet")


# ----------------------------------------------------------------------------- status


# Every event line, not a window of the last few: with a window of 80 a queue of more than about 38 runs
# lost its early "done" lines and the count of finished runs stopped short of the total (seen 2026-11-13).
REPORT = (f"cd {WORKDIR} 2> /dev/null || exit 3; grep -E ' (stage|start|done|FAILED|queue finished|preflight finished)' "
          "logs/preflight.log; r=$(ls -t runs 2> /dev/null | head -1); "
          "[ -n \"$r\" ] && echo \"LAST $r $(tail -1 runs/$r/metrics.jsonl 2> /dev/null | "
          "sed -E 's/.[a-z0-9]+_l[0-9]+.: [-0-9.e+]+, //g' | cut -c1-600)\"; true")  # without the per-layer entries


def cmd_status(args) -> None:
    book = ledger()
    for m in sorted(book.live(), key=lambda m: m["id"]):
        head = f"{m['id']} {m['label']:<7} ${m['dph']:.2f} {minutes_left(m):>5.0f}m left"
        if m["state"] not in ("working", "finished"):
            print(f"{head} | {m['state']}")
            continue
        result = ssh(m, REPORT)
        if result.returncode != 0:
            print(f"{head} | SSH FAILED ({(result.stderr or '').strip()[:60]})")
            continue
        state = fleet.job_state(result.stdout)
        progress = ""
        last = [line for line in result.stdout.splitlines() if line.startswith("LAST ")]
        if last and state["running"] and last[0].split()[1] == state["running"]:
            try:
                progress = " " + fleet.progress(json.loads(last[0].split(" ", 2)[2]))
            except (json.JSONDecodeError, KeyError, IndexError):
                progress = " (no metrics yet)"
        if state["finished"] and m["state"] != "finished":
            book.update(m["id"], state="finished")
        failed = f" FAILED: {','.join(state['failed'])}" if state["failed"] else ""
        print(f"{head} | {'FINISHED' if state['finished'] else state['stage']} {len(state['done'])}/{len(m['configs'])} done"
              f" | {state['running'] or '-'}{progress}{failed}")


# ----------------------------------------------------------------------------- fetch, destroy


def cmd_fetch(args) -> None:
    book = ledger()
    only = set(args.ids)
    failed = False
    for m in sorted(book.live(), key=lambda m: m["id"]):
        if m["state"] not in ("working", "finished") or (only and m["id"] not in only):
            continue
        extra = [WORKDIR, "--checkpoints"] if args.checkpoints else []
        result = subprocess.run(["bash", "scripts/remote/fetch.sh", str(m["port"]), m["host"], *extra],
                                capture_output=True, text=True, cwd=ROOT,
                                env={**os.environ, "LSAE_SSH_OPTIONS": f"-F {ssh_config(m)}"})
        lines = [line for line in (result.stdout + result.stderr).splitlines() if line and not line.startswith("logs are in")]
        print(f"{m['id']}: " + " | ".join(lines)[:300])
        if result.returncode != 0:
            failed = True
    if failed:
        sys.exit(1)  # a fetch that failed, or that merge_runs refused, is not a fetch the collector can rely on


def _destroy(book: fleet.Ledger, m: dict, state: str) -> None:
    vast("destroy", "instance", str(m["id"]), "-y")
    for _ in range(6):
        time.sleep(5)
        listing = instances()
        if listing is not None and all(i.get("id") != m["id"] for i in listing):
            book.update(m["id"], state=state, destroyed=time.time())
            hours = (time.time() - m["created"]) / 3600
            print(f"{m['id']}: destroyed and gone from the listing after {hours:.2f} h (about ${hours * m['dph']:.2f})")
            return
    print(f"{m['id']}: STILL LISTED after destroy: run this again")


def cmd_destroy(args) -> None:
    book = ledger()
    targets = [m for m in book.live() if (args.finished and m["state"] == "finished") or m["id"] in args.ids]
    for m in targets:
        problems = fleet.unverified(ROOT / "runs", m["configs"], m["commit"] or "")
        if problems and not args.force:
            print(f"{m['id']}: kept, its runs are not all here: {problems}")
            continue
        _destroy(book, m, "destroyed")


def cmd_drop(args) -> None:
    book = ledger()
    m = book.get(args.id)
    if args.bad:
        book.mark_bad(m["machine_id"], args.bad)
    _destroy(book, m, "bad" if args.bad else "destroyed")


def cmd_bad(args) -> None:
    """Record a machine id, or with --host a whole host, as never to be rented, without touching any instance."""
    if args.host:
        ledger().mark_bad_host(args.machine_id, args.reason)
        print(f"host {args.machine_id}: none of its machines is rented again ({args.reason})")
    else:
        ledger().mark_bad(args.machine_id, args.reason)
        print(f"machine {args.machine_id}: never rented again ({args.reason})")


def cmd_requeue(args) -> None:
    """Make a machine whose queue is done available to ``launch`` again, once its runs are all here."""
    book = ledger()
    m = book.get(args.id)
    problems = fleet.unverified(ROOT / "runs", m["configs"], m["commit"] or "")
    if problems:
        print(f"{m['id']}: left as it is, its runs are not all here: {problems}")
        return
    book.update(m["id"], state="ready")
    print(f"{m['id']}: ready for another queue ({minutes_left(m):.0f} minutes to its deadline, which does not move)")


def cmd_run(args) -> None:
    """Run one command on one machine and print what it prints."""
    result = ssh(ledger().get(args.id), args.remote_command, timeout=args.timeout)
    print(result.stdout, end="")
    if result.returncode != 0:
        print(f"[exit {result.returncode}] {result.stderr.strip()[:300]}")


def cmd_cost(args) -> None:
    book = ledger()
    total = 0.0
    for m in book.data["machines"]:
        end = m.get("destroyed") or time.time()
        spent = (end - m["created"]) / 3600 * m["dph"]
        total += spent
    user = vast("show", "user")
    credit = user.get("credit") if isinstance(user, dict) else None
    print(f"{len(book.data['machines'])} machines in the ledger, about ${total:.2f} at listed prices; "
          f"{len(book.live())} live; credit ${credit:.2f}" if credit is not None else "credit unreadable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("configs", nargs="+")
    p.add_argument("--machines", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--slack-hours", type=float, default=3.0)
    p.add_argument("--kind", help="cost every config as this timing kind (for arms cost.kind_of does not know)")
    p.set_defaults(run=cmd_plan)
    p = sub.add_parser("rent")
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--minutes", type=int, required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--max-price", type=float, default=0.55)
    p.add_argument("--gpu", default="RTX_4090", help="vast.ai gpu_name, e.g. A100_SXM4 or H100_SXM (fixed-KL task: an 80 GB card for the transcoders)")
    p.add_argument("--disk", type=int, default=40, help="GB of disk")
    p.add_argument("--bandwidth-price", type=float, default=0.02, help="the most a host may charge per GB up or down (dollars)")
    p.set_defaults(run=cmd_rent)
    p = sub.add_parser("wait")
    p.add_argument("--seconds", type=int, default=360)
    p.set_defaults(run=cmd_wait)
    sub.add_parser("contact").set_defaults(run=cmd_contact)
    p = sub.add_parser("launch")
    p.add_argument("plan")
    p.add_argument("--source", help="another checkout of this repository to ship from (default: this one)")
    p.add_argument("--label", help="only machines rented under this label")
    p.add_argument("--job", choices=["preflight", "screen"], default="preflight",
                   help="screen: the lean job for the small-scale screen (scripts/remote/screen.sh)")
    p.add_argument("--parallel", type=int, default=4, help="with --job screen: runs at a time on the machine")
    p.set_defaults(run=cmd_launch)
    p = sub.add_parser("launch-script")
    p.add_argument("--label", required=True)
    p.add_argument("--command", required=True, help="a shell command run from the repository root on the machine")
    p.add_argument("--send", nargs="*", default=[], help="paths sent to the machine before it starts")
    p.add_argument("--expect", nargs="+", required=True, help="paths that must be on the laptop before it is destroyed")
    p.set_defaults(run=cmd_launch_script)
    sub.add_parser("status").set_defaults(run=cmd_status)
    p = sub.add_parser("guard", help="a step's spend against its cap; exits 1 if the planned hours would pass it")
    p.add_argument("--prefix", required=True, help="the step's label prefix, e.g. p1s2-")
    p.add_argument("--cap", type=float, required=True)
    p.add_argument("--hours", type=float, default=0.0, help="GPU-hours about to be launched")
    p.add_argument("--price", type=float, default=0.47)
    p.set_defaults(run=cmd_guard)
    p = sub.add_parser("fetch")
    p.add_argument("ids", nargs="*", type=int)
    p.add_argument("--checkpoints", action="store_true")
    p.set_defaults(run=cmd_fetch)
    p = sub.add_parser("destroy")
    p.add_argument("ids", nargs="*", type=int)
    p.add_argument("--finished", action="store_true")
    p.add_argument("--force", action="store_true", help="destroy even if its runs are not all verified here")
    p.set_defaults(run=cmd_destroy)
    p = sub.add_parser("drop")
    p.add_argument("id", type=int)
    p.add_argument("--bad", help="reason; the host is never rented again")
    p.set_defaults(run=cmd_drop)
    p = sub.add_parser("bad")
    p.add_argument("machine_id", type=int)
    p.add_argument("reason")
    p.add_argument("--host", action="store_true", help="the id is a host id: every machine of that host is excluded")
    p.set_defaults(run=cmd_bad)
    p = sub.add_parser("requeue")
    p.add_argument("id", type=int)
    p.set_defaults(run=cmd_requeue)
    p = sub.add_parser("run")
    p.add_argument("id", type=int)
    p.add_argument("remote_command")
    p.add_argument("--timeout", type=int, default=90)
    p.set_defaults(run=cmd_run)
    sub.add_parser("cost").set_defaults(run=cmd_cost)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
