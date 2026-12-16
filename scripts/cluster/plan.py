"""The cluster's run list for Qwen3-8B and Qwen3-14B (9 Dec), in order of priority: one config path a line.

    python scripts/cluster/plan.py [--contexts 20000] [--out configs/cluster2] [--check] [--first8] [--final]

Writes each config and prints its path. Both models run in the stable recipe of ``improve.large_configs``: the
method with its cut-off following the batch, every arm with its update's gradient norm clipped at 10, the frozen
model in half precision, and the three settings that keep a run inside an 80 GB card; the correction at 3e-5 on
Qwen3-8B and 2e-5 on Qwen3-14B. A run named in ``scripts/cluster/done.txt`` is left out: it has finished elsewhere
and its results are with the lead author.

Order (what finishes first matters most if access ends early):

1. Seed 42 of Qwen3-14B at 128 and 64 a layer: the method, top-k, the tracked cut-off.
2. At 128 a layer, then at 64: Qwen3-14B's seeds 0 and 1, then Qwen3-8B's seeds 42, 0 and 1 (the same three arms; its
   runs of 5 to 8 Dec were not clipped, and 8 of the 26 went through a 50-step window above 2 nats: five of top-k's
   eight, two of the method's, one of the cut-off's; they stay as the record of the first recipe).
3. 32 and 256 a layer on seed 42: Qwen3-14B's three arms, then Qwen3-8B's.
4. 32 and 256 a layer on seeds 0 and 1, the same way: with them every count has three seeds, as on the two small
   models.

``--first8``: Qwen3-8B as first planned instead: only the method, in the first recipe (not clipped, the frozen
model in single precision), on the seeds and counts its baselines of 5 to 7 Dec have. Shorter, and exposed to the
excursions above.

``--check``: two short runs, one a model, for the check before the queues.

``--final`` (15 Dec): the last list, on all four models, every run with its trained weights kept and uploaded
(``final`` below). It is what is run when the driver is started with ``LSAE_PLAN=final``.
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


def ordered(contexts: int, first8: bool = False) -> list[dict]:
    """Every run of the plan, in order, the done ones included."""

    def large(test: str, seeds, counts, **more) -> list[dict]:
        return improve.large_configs(test, contexts, tuple(seeds), tuple(counts), **more)

    def eight(seeds, counts) -> list[dict]:
        if first8:      # the method only, as the baselines of 5 to 7 Dec were run
            return [c for c in large("il8", seeds, counts, recipe="first") if c["run"]["arm"].startswith(METHOD)]
        return large("il8", seeds, counts, recipe="stable")

    out = large("il14", (42,), (128, 64))
    for count in (128, 64):
        out += large("il14", (0, 1), (count,))
        out += eight((42, 0, 1) if not first8 else (0, 1, 42), (count,))
    out += large("il14", (42,), (32, 256)) + eight((42,), (32, 256))
    if not first8:      # the first plan's baselines at 32 and 256 are on seed 42 only
        out += large("il14", (0, 1), (32, 256)) + eight((0, 1), (32, 256))
    return out


SAVED = Path(__file__).resolve().parents[2] / "configs" / "saved-models"


def final() -> list[dict]:
    """The last list (15 Dec), in order of priority: with it the main table has, on each of the four models, six arms
    on three seeds at four budgets (72 runs a model), each with its trained weights kept. Its runs are of two kinds.
    New results: on Qwen3-14B the three arms it lacks (Top-k + Rank-1 Correction, Percentile Band, Top-k Only; 36
    runs), and on the other three models seeds 0 and 1 of the two arms that train nothing (16 runs a model). Repeats:
    every reported run whose trained weights were not kept, again from its own config under a ``-ck`` name
    (``configs/saved-models``, written by ``scripts/derive_saved.py``; ``SOURCES.json`` there names each one's first
    run). Order: the new results on Qwen3-14B, the other models' new seeds, the two small models' repeats (half an
    hour to an hour each), then the repeats on Qwen3-8B and on Qwen3-14B, 64 and 128 a layer first. Last, and not
    part of the main table: a check of Qwen3-8B's rate (the three main arms at a third and three times it)."""
    import json

    from lsae.experiments import published

    baselines = published.model_configs("il14")
    new = baselines["rank1"] + baselines["band"] + baselines["alone"] + published.other_seeds("il14")
    for test in ("il06", "il17", "il8"):
        new += published.other_seeds(test)
    sources = json.loads((SAVED / "SOURCES.json").read_text())

    def repeats(test: str) -> list[dict]:
        names = [n for n, s in sources.items() if s["test"] == test]
        names.sort(key=lambda n: (sources[n]["count"] not in (64, 128), sources[n]["seed"] != 42))     # stable: the main budgets, seed 42 first
        return [yaml.safe_load((SAVED / f"{n}.yaml").read_text()) for n in names]

    return new + repeats("il06") + repeats("il17") + repeats("il8") + repeats("il14") + published.rate_check()


def check(first8: bool = False) -> list[dict]:
    """Two short runs, one a model. Their names end the arm with ``-check``, so that a check can never be taken for,
    skip, or move aside the run of the list it is a short form of."""
    recipe = "first" if first8 else "stable"
    two = [improve.large_configs("il8", 120, check=True, counts=(64,), recipe=recipe)[0], improve.large_configs("il14", 120, check=True, counts=(128,))[0]]
    return [improve.named(c, c["run"]["arm"] + "-check") for c in two]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contexts", type=int, default=20000)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--first8", action="store_true", help="Qwen3-8B as first planned: the method only, not clipped")
    parser.add_argument("--final", action="store_true", help="the last list (15 Dec): all four models, every run's weights kept")
    args = parser.parse_args()
    out = args.out or Path("configs/cluster2-check" if args.check else "configs/cluster2-final" if args.final else "configs/cluster2")
    out.mkdir(parents=True, exist_ok=True)
    finished = done()
    for c in check(args.first8) if args.check else final() if args.final else ordered(args.contexts, args.first8):
        if not args.check and c["run"]["name"] in finished:
            continue
        path = out / f"{c['run']['name']}.yaml"
        path.write_text(yaml.safe_dump(c, sort_keys=False))
        print(path)


if __name__ == "__main__":
    main()
