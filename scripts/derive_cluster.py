"""Configs for the co-author's cluster: ``python scripts/derive_cluster.py <il8|il14> <contexts> [--seeds 42 0 1] [--out DIR]``."""

import argparse
from pathlib import Path

import yaml

from lsae.experiments import improve

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("test", choices=("il8", "il14"))
parser.add_argument("contexts", type=int)
parser.add_argument("--seeds", type=int, nargs="+", default=[42])
parser.add_argument("--out", type=Path, default=Path("configs/cluster"))
parser.add_argument("--counts", type=int, nargs="+", default=[64, 128], help="neurons a layer")
parser.add_argument("--check", action="store_true", help="a few minutes a run: for the check before the day's queues")
parser.add_argument("--tracked", action="store_true", help="the method with its cut-off following the batch (8 Dec); on Qwen3-14B also the settings that fit an 80 GB card")
parser.add_argument("--arms", nargs="+", default=None, help="only the arms whose name starts with one of these (e.g. joint-cut-track)")
parser.add_argument("--rate", type=float, default=None, help="with --tracked: the correction's rate for every arm, in place of the model's own (improve.LARGE_RATE)")
parser.add_argument("--recipe", choices=("first", "stable"), default=None, help="with --tracked: improve.RECIPE's by default (first on Qwen3-8B, stable on Qwen3-14B)")
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
more = {"rate": args.rate} if args.tracked and args.rate is not None else {}
if args.tracked and args.recipe is not None:
    more["recipe"] = args.recipe
build = improve.large_configs if args.tracked else improve.cluster_configs
for c in build(args.test, args.contexts, tuple(args.seeds), check=args.check, counts=tuple(args.counts), **more):
    if args.arms is not None and not any(c["run"]["arm"].startswith(a) for a in args.arms):
        continue
    (args.out / f"{c['run']['name']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(args.out / f"{c['run']['name']}.yaml")
