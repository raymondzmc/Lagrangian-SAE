"""Running a test on several rented machines: who runs what, for how long, and when a machine may go.

The functions here decide; ``scripts/fleet.py`` acts (it calls the vast.ai client and ssh).
"""

import json
import math
import re
from pathlib import Path

from lsae.experiments.t1 import TOKEN_SHA256 as T1_TOKEN_SHA256

IMAGE = "pytorch/pytorch:2.7.1-cuda12.6-cudnn9-runtime"
SEARCH = ("gpu_name=RTX_4090 num_gpus=1 reliability>0.99 verified=true rentable=true inet_down>=800 inet_up>=400 "
          "inet_down_cost<=0.02 inet_up_cost<=0.02 disk_space>=40 cuda_vers>=12.6 direct_port_count>=2 "
          "cpu_cores_effective>=6 cpu_ram>=24 geolocation notin [CN]")
GONE = ("destroyed", "bad", "lost")  # states of a machine that no longer exists


def pick_offers(offers: list[dict], count: int, max_price: float, exclude_machines: set,
                exclude_hosts: frozenset | set = frozenset()) -> list[dict]:
    """The cheapest offers at or under the ceiling, one per machine, none from an excluded machine or host.

    A host (``host_id``) is whoever runs the machines; one host can list many machine ids
    behind the same uplink.
    """
    picked, seen = [], set(exclude_machines)
    for o in sorted(offers, key=lambda o: o["dph_total"]):
        if len(picked) == count:
            break
        if o["dph_total"] > max_price or o["machine_id"] in seen or o.get("host_id") in exclude_hosts:
            continue
        seen.add(o["machine_id"])
        picked.append(o)
    return picked


def split(runs: list[tuple[str, float]], machines: int) -> list[list[tuple[str, float]]]:
    """Queues of (name, hours), longest run first to the least loaded machine; no empty queues."""
    queues: list[list[tuple[str, float]]] = [[] for _ in range(min(machines, len(runs)))]
    for run in sorted(runs, key=lambda r: -r[1]):
        min(queues, key=lambda q: sum(h for _, h in q)).append(run)
    return queues


def deadline_minutes(hours: float, slack_hours: float) -> int:
    """Minutes after which a machine destroys itself: its runs 35% slower than estimated, half an
    hour of set-up, and ``slack_hours`` for the laptop to come back and fetch the results."""
    return math.ceil(60 * (hours * 1.35 + 0.5 + slack_hours))


def parse_ssh_url(text: str) -> tuple[str, int]:
    match = re.search(r"ssh://root@([^:\s]+):(\d+)", text)
    if match is None:
        raise ValueError(f"not an ssh url: {text.strip()[:80]!r}")
    return match.group(1), int(match.group(2))


def job_state(log: str) -> dict:
    """What ``preflight.sh`` has reported so far: its stage, runs done, the run in progress, failures."""
    state = {"stage": None, "done": [], "running": None, "failed": [], "finished": False}
    for line in log.splitlines():
        words = line.split()
        if len(words) < 3:
            continue
        event, name = words[1], words[2].rstrip(":")
        if event == "stage":
            state["stage"] = name
        elif event == "start":
            state["running"] = name
        elif event == "done":
            state["done"].append(name)
            state["running"] = None
        elif event == "FAILED":
            state["failed"].append(name)
            state["running"] = None
        elif event == "preflight" and name == "finished":
            state["finished"] = True
    return state


def progress(row: dict) -> str:
    """A run's last logged step in a few words: what it counts, its error, its coefficient, its pace."""
    parts = [f"step {row['step']}"]
    for key, digits in (("l0", 1), ("active", 0), ("fvu", 3), ("kl", 3)):
        if key in row:
            parts.append(f"{key} {row[key]:.{digits}f}")
    for key, value in row.items():
        if key.endswith("/target"):
            parts.append(f"target {value:.0f}")
            break
    for key, value in row.items():
        if key.endswith("/coef"):
            parts.append(f"coef {value:.2f}")
            break
    if "dead_frac" in row:
        parts.append(f"dead {row['dead_frac']:.3f}")
    parts.append(f"{1000 * row['seconds'] / max(1, row['step']):.0f}ms/step")
    return " ".join(parts)


GPT2_TOKEN_FILE = "openwebtext-gpt2-s42.npy"


def pinned_token_files() -> dict[str, str]:
    """The sha256 each token file must have, by file name, as the experiments pin them."""
    from lsae.experiments import screen, t3

    pinned = {GPT2_TOKEN_FILE: T1_TOKEN_SHA256, Path(screen.TOKEN_FILE).name: screen.TOKEN_SHA256}
    if t3.QWEN.token_sha256 is not None:
        pinned[Path(t3.QWEN.token_file).name] = t3.QWEN.token_sha256
    from lsae.experiments import finetune

    if finetune.TOKEN_SHA256 is not None:
        pinned[Path(finetune.TOKEN_FILE).name] = finetune.TOKEN_SHA256
    from lsae.experiments import improve

    pinned[Path(improve.FRESH_FILE).name] = improve.FRESH_SHA256
    return pinned


def unverified(runs_dir: str | Path, names: list[str], commit: str, pinned: dict[str, str] | None = None) -> dict[str, str]:
    """Runs a machine was given that cannot yet be accepted, each with the reason."""
    pinned = pinned_token_files() if pinned is None else pinned
    problems = {}
    for name in names:
        path = Path(runs_dir) / name / "final.json"
        if not path.exists():
            problems[name] = "no final.json"
            continue
        final = json.loads(path.read_text())
        env = final["environment"]
        if "probe" in final and not (path.parent / "metrics.parquet").exists():
            problems[name] = "no metrics.parquet"   # a run of the improvement loop: its probe's log must be here too
        elif env["git_commit"] != commit:
            problems[name] = f"from commit {env['git_commit'][:7]}, not {commit[:7]}"
        elif env["git_dirty"]:
            problems[name] = "from modified code"
        else:
            token_file = Path(final["data"].get("token_file", GPT2_TOKEN_FILE)).name
            if token_file not in pinned:
                problems[name] = f"its token file {token_file} is not pinned"
            elif final["data"]["token_sha256"] != pinned[token_file]:
                problems[name] = "read another token file"
    return problems


class Ledger:
    """The machines rented and the hosts found bad, in one JSON file that every invocation re-reads."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data = self._read()

    def _read(self) -> dict:
        return json.loads(self.path.read_text()) if self.path.exists() else {"machines": [], "bad": {}}

    def _change(self, edit) -> None:
        """Read the file again, apply ``edit`` to it and write it back, under a lock: several collectors and fleet
        commands write this file at once, and a write from a stale copy lost an update on 18 Nov."""
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path.with_suffix(".lock"), "w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.data = self._read()
            edit(self.data)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.data, indent=1) + "\n")
            temporary.replace(self.path)

    def _save(self) -> None:
        self._change(lambda data: None)

    def add(self, machine: dict) -> None:
        self._change(lambda data: data["machines"].append(machine))

    def get(self, instance_id: int) -> dict:
        return next(m for m in self.data["machines"] if m["id"] == instance_id)

    def update(self, instance_id: int, **fields) -> None:
        self._change(lambda data: next(m for m in data["machines"] if m["id"] == instance_id).update(fields))

    def live(self) -> list[dict]:
        return [m for m in self.data["machines"] if m["state"] not in GONE]

    def mark_bad(self, machine_id: int, reason: str) -> None:
        self._change(lambda data: data["bad"].__setitem__(str(machine_id), reason))

    def bad_machines(self) -> set[int]:
        return {int(key) for key in self.data["bad"]}

    def mark_bad_host(self, host_id: int, reason: str) -> None:
        self._change(lambda data: data.setdefault("bad_hosts", {}).__setitem__(str(host_id), reason))

    def bad_hosts(self) -> set[int]:
        return {int(key) for key in self.data.get("bad_hosts", {})}


def spend(machines: list[dict], label_prefix: str, now: float) -> float:
    """Dollars spent on the machines whose label starts with ``label_prefix``: each one's hours, to its destruction
    or to ``now``, at its hourly price. Bandwidth is not in it (about a cent a session)."""
    total = 0.0
    for m in machines:
        if m["label"].startswith(label_prefix):
            end = m["destroyed"] if m.get("destroyed") is not None else now
            total += m["dph"] * max(0.0, end - m["created"]) / 3600
    return total


def within_cap(spent: float, planned_hours: float, price: float, cap: float, overhead: float = 1.25) -> bool:
    """Whether a launch of ``planned_hours`` at ``price`` an hour, with ``overhead`` for set-up and failed machines,
    keeps a step under its cap."""
    return spent + planned_hours * price * overhead <= cap
