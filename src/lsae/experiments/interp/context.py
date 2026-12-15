"""What a measure is handed: the split's text, its seeds, the arms of a seed set exactly as the preparation set them,
every unit's usage, and the pool. The numbers here are the registered ones
(``plans/2026-12-15-interpretability-search.md``): a change is a change to the registration.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from lsae.experiments.interp import assets, pool

# rows of the token file, none of them read by a run used here (those trained on rows under 40,000, were scaled on
# 40,000 to 41,000 and reported on 41,000 to 43,000)
SPLITS = {
    "discovery": {"seeds": {"il06": (42,)},
                  "rows": {"usage": (43000, 44000), "explain": (44000, 46000), "score": (46000, 49000)},
                  "per_layer": 72, "pool_seed": 1},
    "confirmation": {"seeds": {"il17": (42, 0, 1), "il06": (0, 1)},
                     "rows": {"usage": (50000, 51000), "explain": (51000, 53000), "score": (53000, 56000)},
                     "per_layer": 72, "pool_seed": 2},
}
VALIDATION, TEST = (40000, 41000), (41000, 43000)
# the conditions the pool's probabilities are made from (the same set on every split, whatever else has a checkpoint)
CORE = ("method@64", "topk@64", "cutoff@64", "method@128", "topk@128", "cutoff@128", "method=topk@128", "method=cutoff@128")
QUICK = {"contexts": 16, "per_layer": 4}


def folder(split: str, test: str, quick: bool, root: Path = Path("runs/interp")) -> Path:
    return root / f"{'quick-' if quick else ''}{split}-{test}"


@dataclass
class Context:
    test: str
    split: str
    model: object
    store: object                      # the token file (``store.rows((start, stop))``)
    out: Path
    quick: bool
    runs: Path = Path("runs")
    batch_contexts: int = 8
    record: dict = field(default_factory=dict)      # seed (as text) -> condition key -> how it was set
    usages: dict = field(default_factory=dict)      # seed -> condition key -> counts [layers, neurons, 2]
    pool: dict | None = None                        # units [n, 3], q [n]
    _loaded: tuple | None = None

    @property
    def seeds(self) -> tuple[int, ...]:
        return SPLITS[self.split]["seeds"][self.test]

    def rows(self, part: str) -> np.ndarray:
        """The split's text for a purpose: ``usage``, ``explain`` or ``score`` (also ``validation`` and ``test``)."""
        span = {"validation": VALIDATION, "test": TEST}.get(part) or SPLITS[self.split]["rows"][part]
        rows = self.store.rows(span)
        return rows[:QUICK["contexts"]] if self.quick else rows

    def arms(self, seed: int) -> dict:
        """The conditions of a seed (one seed's masks are held at a time), set as the preparation recorded them."""
        if self._loaded is None or self._loaded[0] != seed:
            self._loaded = None
            solved = self.record.get(str(seed))
            self._loaded = (seed, assets.conditions(self.test, seed, self.model, self.runs, solved=solved)[0])
        return self._loaded[1]

    def usage(self, seed: int, key: str) -> np.ndarray:
        return self.usages[str(seed)][key]

    def unit_usage(self, seed: int, key: str) -> np.ndarray:
        """An arm's usage of each unit of the pool."""
        return pool.usage_of(self.usage(seed, key), self.pool["units"])

    def save(self, name: str, result: dict, arrays: dict | None = None) -> Path:
        self.out.mkdir(parents=True, exist_ok=True)
        path = self.out / f"{name}.json"
        path.write_text(json.dumps(result, indent=1))
        if arrays:
            np.savez_compressed(self.out / f"{name}.npz", **arrays)
        return path


def load(test: str, split: str, model, store, quick: bool = False, runs: Path = Path("runs"), root: Path = Path("runs/interp")) -> Context:
    """A context from a finished preparation (``scripts/interp.py prepare``)."""
    out = folder(split, test, quick, root)
    prepared = json.loads((out / "prepared.json").read_text())
    arrays = np.load(out / "prepared.npz")
    usages = {}
    for name in arrays.files:
        if name.startswith("usage|"):
            _, seed, key = name.split("|")
            usages.setdefault(seed, {})[key] = arrays[name]
    return Context(test, split, model, store, out, quick, runs, prepared["batch_contexts"], prepared["record"], usages,
                   {"units": arrays["units"], "q": arrays["q"]})
