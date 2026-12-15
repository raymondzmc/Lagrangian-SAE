"""Configs that run a reported run again so that its trained weights are kept (15 Dec 2026).

    python scripts/derive_saved.py [--fetched LIST.json]

Many reported runs were collected without their checkpoints (rented machines, since destroyed; the cluster job of
the large models). For every run the tables read on the four models that has no checkpoint on
this machine (and is not in LIST.json, the runs whose checkpoint is being copied from the cluster), this writes the
run's own ``config.yaml`` again under a new name: ``-ck`` before the count (``-ck2`` in place of a ``-ck`` it has). Nothing
else is changed, so the repeat differs from the first run only in the card it ran on. -> configs/saved-models/
and its list with each repeat's first run, configs/saved-models/SOURCES.json.
"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
import published_tables as T  # noqa: E402

from lsae.config import RunConfig  # noqa: E402
from lsae.experiments import improve, published as P  # noqa: E402

OUT = Path("configs/saved-models")
TESTS = ("il06", "il17", "il8", "il14")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fetched", type=Path)
    args = parser.parse_args()
    fetched = set(json.loads(args.fetched.read_text())) if args.fetched else set()
    OUT.mkdir(parents=True, exist_ok=True)
    sources, missing = {}, []
    for test in TESTS:
        T.use(test)
        arms = ("tuned", "cutoff", "method") if test in P.LARGE else ("tuned", "cutoff", "method", "rank1", "band", "alone")
        for arm in arms:
            for count in P.COUNTS:
                for seed in ((P.SEED,) if arm in ("band", "alone") else P.SEEDS):
                    runs = [r for r in T.names(arm, count, seed) if (T.RUNS / r / "final.json").exists()]
                    if not runs:
                        missing.append((test, arm, count, seed))
                        continue
                    if any((T.RUNS / r / "checkpoint.pt").exists() or r in fetched for r in runs):
                        continue
                    first = runs[0]
                    if test in P.LARGE:    # the cluster job's runs: their configs are the builder's (four folders hold an
                        # earlier rented run of the same name, whose config.yaml is not the cluster run's)
                        built = improve.large_configs(test, P.LARGE_CONTEXTS, (seed,), (count,), recipe="stable")
                        config = next(c for c in built if c["run"]["name"] == first)
                    else:
                        config = yaml.safe_load((T.RUNS / first / "config.yaml").read_text())
                    k = improve.k_for(test, count)
                    assert first.count(f"-K{k}-") == 1 and config["run"]["name"] == first, first
                    config["run"]["name"] = T.repeat_of(first, k)
                    config["run"]["arm"] = config["run"]["name"][len(test) + 1:].rsplit(f"-K{k}-", 1)[0]
                    assert config["run"].get("init_from") is None, first
                    RunConfig.model_validate(config)
                    (OUT / f"{config['run']['name']}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
                    sources[config["run"]["name"]] = {"first": first, "test": test, "arm": arm, "count": count, "seed": seed}
    (OUT / "SOURCES.json").write_text(json.dumps(sources, indent=1) + "\n")
    by = {}
    for s in sources.values():
        by[(s["test"], s["arm"])] = by.get((s["test"], s["arm"]), 0) + 1
    print(f"{len(sources)} configs in {OUT}: " + ", ".join(f"{t} {a} {n}" for (t, a), n in by.items()))
    if missing:
        print("no finished run found for:", missing)


if __name__ == "__main__":
    main()
