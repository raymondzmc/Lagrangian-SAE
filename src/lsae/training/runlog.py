"""What a run leaves on disk: runs/<name>/{config.yaml, metrics.jsonl, checkpoint.pt, final.json}."""

import json
import platform
from importlib import metadata
import subprocess
import sys
from pathlib import Path

import torch
import yaml


class RunDir:
    def __init__(self, root: str | Path, name: str, force: bool = False):
        self.path = Path(root) / name
        if (self.path / "final.json").exists() and not force:
            raise FileExistsError(f"{self.path} holds a finished run; pass force to replace it")
        self.path.mkdir(parents=True, exist_ok=True)
        for stale in ("metrics.jsonl", "final.json", "checkpoint.pt", "metrics.parquet"):
            (self.path / stale).unlink(missing_ok=True)
        self._metrics = self.path / "metrics.jsonl"

    def write_config(self, cfg) -> None:
        (self.path / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    def log(self, row: dict) -> None:
        with open(self._metrics, "a") as handle:
            handle.write(json.dumps(row) + "\n")

    def save_checkpoint(self, state: dict) -> None:
        torch.save(state, self.path / "checkpoint.pt")

    def save_snapshot(self, step: int, state: dict) -> None:
        (self.path / "snapshots").mkdir(exist_ok=True)
        torch.save({**state, "step": step}, self.path / "snapshots" / f"step-{step:06d}.pt")

    def write_final(self, final: dict) -> None:
        (self.path / "final.json").write_text(json.dumps(final, indent=2) + "\n")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def environment(device: str) -> dict:
    versions = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformer_lens": metadata.version("transformer-lens"),
    }
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git("status", "--porcelain", "--untracked-files=no") != "",
        "versions": versions,
        "platform": platform.platform(),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
    }
