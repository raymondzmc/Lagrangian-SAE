"""Gate 2's price read on neurons (plan of 2026-11-17): ``python scripts/read_prices.py <run patterns>``.

Each run's mask is read on the first ``--read-contexts`` test contexts (978 by default: about 1M GPT-2 tokens) and
checked by the exact toggle on 200 of its neurons over the next ``--toggle-contexts`` (98: about 100,000 tokens);
``read-prices.json`` goes into its directory. Qwen's test split holds 2,000 contexts of 256 tokens, so its read uses
1,800 and 200 (about 460,000 and 51,000 tokens).
Runs on a GPU. A run without a checkpoint, or already read, is named and left out.
"""

import argparse
from pathlib import Path

import yaml

from lsae.data.tokens import TokenStore
from lsae.evaluation.prices import read_prices
from lsae.run import load_model

READ_CONTEXTS, TOGGLE_CONTEXTS = 978, 98


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--read-contexts", type=int, default=READ_CONTEXTS)
    parser.add_argument("--toggle-contexts", type=int, default=TOGGLE_CONTEXTS)
    args = parser.parse_args()
    models = {}
    for run_dir in sorted({p for pattern in args.patterns for p in args.runs.glob(pattern)}):
        if not (run_dir / "checkpoint.pt").exists():
            print(f"{run_dir.name}: no checkpoint; left out", flush=True)
            continue
        if (run_dir / "read-prices.json").exists():
            print(f"{run_dir.name}: already read", flush=True)
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        key = (cfg["model"]["name"], cfg["run"]["device"])
        if key not in models:
            models[key] = load_model(*key)
        start = cfg["data"]["test"][0]
        rows = TokenStore(cfg["data"]["token_file"]).rows((start, start + args.read_contexts + args.toggle_contexts))
        out = read_prices(run_dir, models[key], rows[:args.read_contexts], rows[args.read_contexts:])
        print(f"{run_dir.name}: read {out['read']} neurons, spread {out['ratio']}, marginal against exact "
              f"{out['rank_correlation_marginal_exact']}", flush=True)


if __name__ == "__main__":
    main()
