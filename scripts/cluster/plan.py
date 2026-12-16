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


MAIN = Path(__file__).resolve().parents[2] / "configs" / "main-table"


def final() -> list[dict]:
    """The last list (15 Dec): the whole main table in one recipe, and nothing of it left on another machine. Four
    models x six arms x four budgets x three seeds = 288 runs (``lsae.experiments.published.main_table``; the cell
    of each is in ``configs/main-table/MANIFEST.json``), every one with its trained weights uploaded. On Qwen3-0.6B
    and Qwen3-1.7B all 72 are new: the large models' recipe replaces theirs. On Qwen3-8B and Qwen3-14B a cell that
    was reported is run again under a ``-ck`` name, because its weights were not kept. Order: what has no result
    yet first (Qwen3-14B's three missing arms, the two small models, the new seeds on Qwen3-8B), then the repeats on
    Qwen3-8B and Qwen3-14B, each group with 64 and 128 a layer and seed 42 first. Before the repeats, and not part
    of the main table: the check of Qwen3-8B's rate (the three main arms at a third and three times it), which
    ``scripts/rate_check.py`` reads by a fixed rule. If that rule moves an arm to another rate, the arm's 12
    Qwen3-8B cells at that rate are added at the end of the list by themselves, once the check's runs are in
    ``runs/``."""
    from lsae.experiments import published

    cells = published.main_table()

    def group(cell: dict) -> int:
        if cell["repeats"] is None:
            return {"il14": 0, "il06": 1, "il17": 2, "il8": 3}[cell["test"]]
        return 4 if cell["test"] == "il8" else 5

    cells.sort(key=lambda c: (group(c), c["neurons_a_layer"] not in (64, 128), c["seed"] != 42))      # stable within a group
    new = [c["config"] for c in cells if group(c) < 4]
    return new + published.rate_check() + [c["config"] for c in cells if group(c) >= 4] + owed()


def owed(runs: Path = Path("runs")) -> list[dict]:
    """The Qwen3-8B cells the rate check asks for: none until its runs have finished, none if every arm keeps its rate."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("rate_check", Path(__file__).resolve().parents[1] / "rate_check.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    out = []
    for arm in rc.KEYS:
        scores = {rate: rc.score(runs, rc.candidates(arm, rate)) for rate in rc.RATES}
        if any(v is None for v in scores.values()) or rc.decide(scores) == improve.LARGE_RATE[rc.TEST]:
            continue
        for seed in (42, 0, 1):
            for count in (64, 128, 32, 256):
                configs = improve.large_configs(rc.TEST, 20000, (seed,), (count,), rate=rc.decide(scores), recipe="stable")
                out.append(next(c for c in configs if c["run"]["arm"].startswith(rc.KEYS[arm])))
    return out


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
