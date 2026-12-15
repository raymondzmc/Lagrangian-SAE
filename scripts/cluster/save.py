"""Send the cluster's results to a private Hugging Face dataset repository, so nothing is lost when access ends.

    python scripts/cluster/save.py            # once
    python scripts/cluster/save.py --every 20 # again every 20 minutes, until stopped
    python scripts/cluster/save.py --run NAME # one finished run with its checkpoint; exit 0 only if the checkpoint is there

Needs HF_TOKEN (with write permission) in .env, or failing that in the environment. The repository is ``<the token's account>/lsae-cluster``
(private; created if missing) unless LSAE_SAVE_REPO names another. Sent: every run folder of the two models (config,
metrics, final.json, behaviour.json, and the trained checkpoint unless LSAE_SAVE_CHECKPOINTS=0), the configs, and
everything under logs/, into which each save first writes the commit with any change to tracked files
(git-state.txt), the GPUs (machine.txt) and the state of every run (status.txt). Nothing has to be sent by hand. A file
already sent and unchanged is not sent again. Get it back with:  hf download <repo> --repo-type dataset --local-dir .
"""

import argparse
import os
import time
from pathlib import Path


def token() -> str:
    """The token of ``.env`` (the one the lead author sent: results must reach their account), else the environment's."""
    value = ""
    if Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            if line.startswith("HF_TOKEN="):
                value = line.split("=", 1)[1].strip().strip("'\"")
    value = value or os.environ.get("HF_TOKEN", "")
    if not value:
        raise SystemExit("no HF_TOKEN in the environment or in .env: results cannot be saved off this machine")
    return value


PATTERNS = ["runs/il8-*/**", "runs/il14-*/**", "runs/il06-*/**", "runs/il17-*/**", "logs/**", "configs/cluster/**", "configs/cluster-check/**",
            "configs/cluster2/**", "configs/cluster2-check/**", "configs/cluster2-final/**", "configs/saved-models/**"]
IGNORED = ["**/snapshots/**", "**/checkpoint.pt", "logs/day.alive"]


def record() -> None:
    """What the lead author would otherwise have to ask for, written into logs/ so that it is sent with everything
    else: the commit and any change to tracked files, the machine's GPUs, and the state of every run."""
    import subprocess

    def out(*command: str) -> str:
        try:
            return subprocess.run(command, capture_output=True, text=True, timeout=120).stdout
        except (OSError, subprocess.TimeoutExpired) as error:
            return f"({' '.join(command)}: {type(error).__name__})\n"

    Path("logs").mkdir(exist_ok=True)
    Path("logs/git-state.txt").write_text(
        "commit " + out("git", "rev-parse", "HEAD") + "\n# git status --porcelain --untracked-files=no\n" + out("git", "status", "--porcelain", "--untracked-files=no")
        + "\n# git diff\n" + out("git", "diff"))
    Path("logs/machine.txt").write_text(out("nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"))
    Path("logs/status.txt").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()) + out("bash", "scripts/cluster/run_day.sh", "status"))


def save() -> str:
    from huggingface_hub import HfApi

    api = HfApi(token=token())
    repo = os.environ.get("LSAE_SAVE_REPO") or f"{api.whoami()['name']}/lsae-cluster"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    record()
    patterns = PATTERNS
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    # the small files first and by themselves, so a refused or interrupted checkpoint upload cannot hold them back
    api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=".", allow_patterns=patterns,
                      ignore_patterns=IGNORED, commit_message=f"results at {stamp}")
    if os.environ.get("LSAE_SAVE_CHECKPOINTS", "1") != "0":
        finished = [str(f.parent) for f in Path("runs").glob("il*/final.json") if f.parent.name.startswith(("il8-", "il14-", "il06-", "il17-"))]
        for run in sorted(finished):       # only finished runs: a checkpoint is 5 GB and is written once
            api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=run, path_in_repo=run,
                              allow_patterns=["checkpoint.pt"], commit_message=f"checkpoint of {Path(run).name}")
    return repo


def out_of_room(error: Exception) -> bool:
    """Whether an upload was refused for the account's private storage limit (and not for the network or the token)."""
    text = f"{type(error).__name__} {error}".lower()
    return any(word in text for word in ("storage limit", "storage quota", "quota", "exceeded your", "payment required", "402"))


WEIGHTS_ONLY = ["checkpoint.pt", "config.yaml", "final.json", "behaviour.json"]      # what the public repository gets: no logs


def save_run(name: str) -> str:
    """One finished run, its checkpoint included, and a check that the repository now holds that checkpoint at its
    full size: only then may the local copy be deleted (the last list keeps every run's trained weights). If the
    private repository refuses it for the account's private storage limit, the checkpoint goes instead, with the
    run's config and results and nothing else, to the public repository ``<account>/lsae-checkpoints`` (or
    LSAE_PUBLIC_REPO): the lead author's decision of 15 Dec, since public storage has room and the weights are to
    be released with the paper. Nothing else of the checkout is ever made public."""
    from huggingface_hub import HfApi

    api = HfApi(token=token())
    account = api.whoami()["name"]
    repo = os.environ.get("LSAE_SAVE_REPO") or f"{account}/lsae-cluster"
    folder = Path("runs") / name
    local = folder / "checkpoint.pt"
    if not (folder / "final.json").exists() or not local.exists():
        raise SystemExit(f"runs/{name} has no final.json or no checkpoint.pt: nothing sent")

    def send(to: str, private: bool, allow) -> None:
        api.create_repo(to, repo_type="dataset", private=private, exist_ok=True)
        api.upload_folder(repo_id=to, repo_type="dataset", folder_path=str(folder), path_in_repo=f"runs/{name}", allow_patterns=allow,
                          ignore_patterns=["snapshots/**", ".lock"], commit_message=f"{name} with its checkpoint")

    try:
        send(repo, True, None)
    except Exception as error:
        if not out_of_room(error) or os.environ.get("LSAE_PUBLIC_FALLBACK", "1") == "0":
            raise
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "the private repository is full:", str(error)[:200], flush=True)
        repo = os.environ.get("LSAE_PUBLIC_REPO") or f"{account}/lsae-checkpoints"
        send(repo, False, WEIGHTS_ONLY)
    there = {f.path: f.size for f in api.list_repo_tree(repo, path_in_repo=f"runs/{name}", repo_type="dataset") if hasattr(f, "size")}
    if there.get(f"runs/{name}/checkpoint.pt") != local.stat().st_size:
        raise SystemExit(f"the checkpoint of {name} is not in {repo} at its full size: the local copy is kept")
    return repo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--every", type=float, default=None, help="minutes between saves; without it, save once")
    parser.add_argument("--run", default=None, help="send this one finished run with its checkpoint, and verify it")
    args = parser.parse_args()
    if args.run:
        print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "checkpoint saved:", args.run, "in", save_run(args.run), flush=True)
        raise SystemExit(0)
    while True:
        try:
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "saved to the private dataset repository", save(), flush=True)
        except SystemExit:
            raise
        except Exception as error:      # a failed upload must not stop the loop: the next one sends what this one did not
            print(time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "SAVE FAILED:", type(error).__name__, str(error)[:300], flush=True)
            if args.every is None:
                raise SystemExit(1)
        if args.every is None:
            break
        time.sleep(60 * args.every)
