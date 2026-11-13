"""Run configs one after another on this machine: ``python scripts/run_local.py configs/screen-ref/*.yaml``.

The model is loaded once per model name. A config whose run has finished is skipped, so the
same command can be given again after an interruption. A run that fails is reported and the
queue goes on.
"""

import argparse
import json
import time
import traceback
from pathlib import Path

from lsae.config import load_config
from lsae.run import execute, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("configs", type=Path, nargs="+")
    args = parser.parse_args()
    models = {}
    for index, path in enumerate(args.configs, 1):
        cfg = load_config(path)
        if (Path(cfg.run.out_dir) / cfg.run.name / "final.json").exists():
            print(f"[{index}/{len(args.configs)}] {cfg.run.name}: finished already", flush=True)
            continue
        key = (cfg.model.name, cfg.run.device)
        if key not in models:
            models[key] = load_model(*key)
        started = time.time()
        try:
            final = execute(cfg, model=models[key])
        except Exception:  # noqa: BLE001 - one bad config must not stop the queue
            print(f"[{index}/{len(args.configs)}] {cfg.run.name}: FAILED\n{traceback.format_exc()}", flush=True)
            continue
        e = final["eval"]
        print(f"[{index}/{len(args.configs)}] {cfg.run.name}: {time.time() - started:.0f} s  " + json.dumps(
            {"l0": round(e["l0"], 2), "ev": round(e["explained_variance"], 4), "ce_delta": round(e.get("ce_delta", float("nan")), 4),
             "dead": round(e["dead_frac"], 3)}), flush=True)


if __name__ == "__main__":
    main()
