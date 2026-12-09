"""The cluster's run list for Qwen3-8B and Qwen3-14B (9 Dec), in order of priority: one config path a line.

    python scripts/cluster/plan.py [--contexts 20000] [--out configs/cluster2] [--check]

Writes each config and prints its path. The method is the form with its cut-off following the batch
(``improve.large_configs``); on Qwen3-14B every arm takes the correction at 2e-5 and the three settings that let a
run fit an 80 GB card. A run named in ``scripts/cluster/done.txt`` is left out: it has finished elsewhere and its
results are with the lead author.

Order (what finishes first matters most if access ends early):

1. Qwen3-14B at 128 a layer, seeds 0 and 1: the method, the tracked cut-off, top-k.
2. Qwen3-8B, the method only (its baselines ran on 5 to 7 Dec): seed 0 at 64 a layer (the seed that collapsed without
   tracking), seed 0 at 128, seed 1 at 64, seed 1 at 128.
3. Qwen3-14B at 64 a layer, seeds 0 and 1: the three arms.
4. Seed 42 of anything above that is not done.
5. 32 and 256 a layer on seed 42: Qwen3-14B's three arms, then Qwen3-8B's method.

``--check``: two short runs, one a model, for the check before the queues.
"""

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from lsae.experiments import improve  # noqa: E402

DONE = Path(__file__).with_name("done.txt")
METHOD = "joint-cut-track"


def done() -> set[str]:
    if not DONE.exists():
        return set()
    return {line.split("#")[0].strip() for line in DONE.read_text().splitlines()} - {""}


def ordered(contexts: int) -> list[dict]:
    """Every run of the plan, in order, the done ones included."""

    def large(test: str, seeds, counts, method_only: bool = False) -> list[dict]:
        runs = improve.large_configs(test, contexts, tuple(seeds), tuple(counts))
        return [c for c in runs if not method_only or c["run"]["arm"].startswith(METHOD)]

    eight = {(c["run"]["seed"], round(c["eval"]["matched"]["target_l0"]) // 36): c for c in large("il8", (42, 0, 1), (64, 128), method_only=True)}
    out = large("il14", (0, 1), (128,))
    out += [eight[0, 64], eight[0, 128], eight[1, 64], eight[1, 128]]
    out += large("il14", (0, 1), (64,))
    out += [eight[42, 64], eight[42, 128]] + large("il14", (42,), (128, 64))
    out += large("il14", (42,), (32, 256)) + large("il8", (42,), (32, 256), method_only=True)
    return out


def check() -> list[dict]:
    return [improve.large_configs("il8", 120, check=True, counts=(64,))[0], improve.large_configs("il14", 120, check=True, counts=(128,))[0]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contexts", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    out = args.out or Path("configs/cluster2-check" if args.check else "configs/cluster2")
    out.mkdir(parents=True, exist_ok=True)
    finished = done()
    for c in check() if args.check else ordered(args.contexts):
        if not args.check and c["run"]["name"] in finished:
            continue
        path = out / f"{c['run']['name']}.yaml"
        path.write_text(yaml.safe_dump(c, sort_keys=False))
        print(path)


if __name__ == "__main__":
    main()
