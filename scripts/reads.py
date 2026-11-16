"""Stage 1's reads from finished runs' checkpoints (plan of 2026-11-14); nothing is trained.

    python scripts/reads.py gate 'c2-BatchTopK-b*' 'c2-gthr-v2-b*'
    python scripts/reads.py price 'c2-BatchTopK-b32-*' --token-file data/tokens/<file>.npy --rows 0 8000
    python scripts/reads.py dead 'dl-*' 's4-*-k256-s1' --token-file data/tokens/<file>.npy --rows 0 9800

``gate`` writes ``read-gate.json`` into each run's directory: the cut's noise and the gate's elasticity on held-out
batches of 8, 32 and 128 contexts. ``price`` writes ``read-price.json``: the price per latent on the rows named
(at least 1M tokens are asked for by the plan). ``dead`` (plan of 2026-11-16) writes ``read-dead.json``: the share
of latents that never fire on the rows named, the share silent at the end of training, the explained variance on the
validation rows and, for a run with a threshold per latent, the thresholds against the firing rates. A run without a
checkpoint is named and left out.
"""

import argparse
import json
from pathlib import Path

import yaml

from lsae.data.tokens import TokenStore
from lsae.evaluation.reads import read_dead, read_gate, read_price
from lsae.run import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("read", choices=["gate", "price", "dead"])
    parser.add_argument("patterns", nargs="+")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--token-file", type=Path, help="price, dead: the token file to read rows from")
    parser.add_argument("--rows", type=int, nargs=2, metavar=("START", "STOP"), help="price, dead: the rows of that file")
    parser.add_argument("--min-fires", type=int, default=10)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[8, 32, 128],
                        help="gate: contexts per held-out batch (at T1's scale one batch of 8 is all a GPU holds)")
    args = parser.parse_args()
    if args.read != "gate" and (args.token_file is None or args.rows is None):
        parser.error(f"{args.read} needs --token-file and --rows")
    models = {}
    tokens = named = None
    if args.read != "gate":
        store = TokenStore(args.token_file)
        tokens = store.rows(tuple(args.rows))
        named = f"{args.token_file.name} rows {args.rows[0]} to {args.rows[1]} (sha256 {store.sha256()})"
    for run_dir in sorted({path for pattern in args.patterns for path in args.runs.glob(pattern)}):
        if not (run_dir / "checkpoint.pt").exists() or not (run_dir / "final.json").exists():
            print(f"{run_dir.name}: no finished run with a checkpoint; left out", flush=True)
            continue
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
        key = (cfg["model"]["name"], cfg["run"]["device"])
        if key not in models:
            models[key] = load_model(*key)
        if args.read == "gate":
            out = read_gate(run_dir, models[key], batch_sizes=tuple(args.batch_sizes))
            line = {contexts: {k: round(v, 4) for k, v in row.items() if k in ("cut_cv", "elasticity_at_cut", "elasticity_at_gate")}
                    for contexts, row in out["by_batch_contexts"].items()}
        elif args.read == "dead":
            if (run_dir / "read-dead.json").exists():
                print(f"{run_dir.name}: already read", flush=True)
                continue
            out = read_dead(run_dir, models[key], tokens, named)
            line = {"val_ev": round(out["val"]["explained_variance"], 5), "eval_never_fired": round(out["eval_never_fired"], 4),
                    "held_out_never_fired": round(out["held_out"]["never_fired"], 4), "silent_at_end": round(out["training"]["silent"], 4),
                    "threshold_rate_correlation": out.get("thresholds", {}).get("rank_correlation_with_firing_rate")}
        else:
            out = read_price(run_dir, models[key], tokens, args.min_fires, named)
            line = {k: out.get(k) for k in ("tokens", "live", "p10", "p50", "p90", "p90_over_p10",
                                            "rank_correlation_with_firing_rate", "rank_correlation_with_mean_activation")}
        print(f"{run_dir.name}: {json.dumps(line)}", flush=True)


if __name__ == "__main__":
    main()
