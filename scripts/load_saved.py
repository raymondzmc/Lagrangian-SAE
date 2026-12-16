"""Load a model of the main table, fetching it from Hugging Face if it is not on this machine.

    python scripts/load_saved.py --list                                   # every cell: on this machine, on Hugging Face, or missing
    python scripts/load_saved.py --model Qwen3-8B --arm "Lagrangian Mask" --neurons 64 --seed 42
    python scripts/load_saved.py --run il8-topk-rcorr-fresh-b1-lr3e-05-clip10-ck-K2304-s42 --fetch-only

Every run of the main table is stored the same way: the dataset repository holds ``runs/<run>/`` with ``config.yaml``,
``final.json``, ``behaviour.json``, the metrics and ``checkpoint.pt`` (the trained weights), and
``configs/main-table/MANIFEST.json`` names the run of each cell (model, arm, neurons a layer, seed). The private
repository ``<account>/lsae-cluster`` (or LSAE_SAVE_REPO) is looked in first, then the public
``<account>/lsae-checkpoints`` (or LSAE_PUBLIC_REPO), which receives a checkpoint only when the private one is full.
Needs HF_TOKEN in ``.env`` or the environment for the private repository. In Python:

    from load_saved import load
    cfg, store, model, trainable = load("Qwen3-8B", "Lagrangian Mask", 64, 42)
"""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "main-table" / "MANIFEST.json"
FILES = ["config.yaml", "final.json", "behaviour.json", "checkpoint.pt"]


def manifest() -> list[dict]:
    return json.loads(MANIFEST.read_text())


def cell(model: str, arm: str, neurons: int, seed: int) -> dict:
    found = [c for c in manifest() if c["model"].lower() == model.lower() and c["name"].lower() == arm.lower()
             and c["neurons_a_layer"] == neurons and c["seed"] == seed]
    if len(found) != 1:
        names = sorted({c["name"] for c in manifest()})
        raise SystemExit(f"no cell {model} / {arm} / {neurons} / seed {seed}; models Qwen3-0.6B, 1.7B, 8B, 14B; arms {names}; neurons 32, 64, 128, 256; seeds 42, 0, 1")
    return found[0]


def _token() -> str | None:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                return line.split("=", 1)[1].strip().strip("'\"")
    return os.environ.get("HF_TOKEN")


def repositories(api) -> list[str]:
    account = api.whoami()["name"]
    return [os.environ.get("LSAE_SAVE_REPO") or f"{account}/lsae-cluster", os.environ.get("LSAE_PUBLIC_REPO") or f"{account}/lsae-checkpoints"]


def fetch(run: str) -> Path:
    """The run's folder on this machine with its checkpoint, downloaded if it is not there."""
    folder = ROOT / "runs" / run
    if (folder / "checkpoint.pt").exists() and (folder / "config.yaml").exists():
        return folder
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(token=_token())
    for repo in repositories(api):
        try:
            there = {f.path for f in api.list_repo_tree(repo, path_in_repo=f"runs/{run}", repo_type="dataset")}
        except Exception:
            continue
        if f"runs/{run}/checkpoint.pt" not in there:
            continue
        for name in FILES:
            if f"runs/{run}/{name}" in there and not (folder / name).exists():     # a file already here is never replaced
                hf_hub_download(repo, f"runs/{run}/{name}", repo_type="dataset", local_dir=ROOT, token=_token())
        return folder
    raise SystemExit(f"{run}: no checkpoint on this machine or in the repositories")


def load(model: str, arm: str, neurons: int, seed: int):
    from lsae.run import load_run

    return load_run(fetch(cell(model, arm, neurons, seed)["run"]))


def listing() -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=_token())
    remote: dict[str, str] = {}
    for repo in repositories(api):
        try:
            for f in api.list_repo_tree(repo, path_in_repo="runs", repo_type="dataset", recursive=True):
                if f.path.endswith("/checkpoint.pt"):
                    remote.setdefault(f.path.split("/")[1], repo.split("/")[1])
        except Exception:
            pass
    counts: dict[tuple, int] = {}
    for c in manifest():
        here = (ROOT / "runs" / c["run"] / "checkpoint.pt").exists()
        where = remote.get(c["run"], "") + (" + here" if here and c["run"] in remote else "here" if here else "")
        counts[c["model"], where or "missing"] = counts.get((c["model"], where or "missing"), 0) + 1
        print(f"{c['model']:11s} {c['name']:26s} {c['neurons_a_layer']:4d} s{c['seed']:<3d} {where or 'MISSING':22s} {c['run']}")
    for (model, where), n in sorted(counts.items()):
        print(f"SUMMARY {model}: {n} {where}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--arm")
    parser.add_argument("--neurons", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run")
    parser.add_argument("--fetch-only", action="store_true")
    args = parser.parse_args()
    if args.list:
        listing()
    else:
        run = args.run or cell(args.model, args.arm, args.neurons, args.seed)["run"]
        folder = fetch(run)
        print("here:", folder)
        if not args.fetch_only:
            from lsae.run import load_run

            cfg, store, model, trainable = load_run(folder)
            print("loaded", run, "|", sum(p.numel() for p in trainable.parameters()), "trained numbers on", cfg.model.name)
