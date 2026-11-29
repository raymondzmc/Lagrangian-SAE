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
args = parser.parse_args()
args.out.mkdir(parents=True, exist_ok=True)
for c in improve.cluster_configs(args.test, args.contexts, tuple(args.seeds), check=args.check, counts=tuple(args.counts)):
    (args.out / f"{c['run']['name']}.yaml").write_text(yaml.safe_dump(c, sort_keys=False))
    print(args.out / f"{c['run']['name']}.yaml")
