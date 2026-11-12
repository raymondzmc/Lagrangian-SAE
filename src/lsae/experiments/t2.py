"""T2's inputs: the same arm trained at five layers and five budgets.

The plan took these numbers from the paper's runs; those are set aside, so they are
trained again here with T1's settings. A run is T1's config for that arm with the hook
moved to another layer. Layer 8 at T1's own budgets is not repeated: T1's seed-42 runs
are those points.
"""

import json
import re
from pathlib import Path

from lsae.experiments import t1

LAYERS = (2, 4, 6, 8, 10)
KS = (16, 32, 64, 128, 256)
SEED = 42
METHODS = ("TopK", "A")
T1_LAYER = 8


def config(method: str, layer: int, k: int) -> dict:
    c = t1.config(method, k, SEED)
    hook = f"blocks.{layer}.hook_resid_pre"
    c["site"] = {"input": hook, "target": hook}
    c["run"].update({"name": f"t2-{method}-l{layer}-k{k}-s{SEED}", "test": "t2", "arm": f"{method}-l{layer}"})
    return c


def configs(methods=("TopK",)) -> list[dict]:
    return [config(method, layer, k) for method in methods for layer in LAYERS for k in KS
            if not (layer == T1_LAYER and k in t1.KS)]


def points(runs_dir: str | Path) -> list[dict]:
    """One row per finished run on a T2 curve: method, layer, realised L0, explained variance."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*/final.json")):
        name = path.parent.name
        own = re.fullmatch(rf"t2-(?P<method>.+)-l(?P<layer>\d+)-k\d+-s{SEED}", name)
        shared = re.fullmatch(rf"t1-(?P<method>{'|'.join(METHODS)})-k\d+-s{SEED}", name)
        if own is None and shared is None:
            continue
        final = json.loads(path.read_text())
        match = own or shared
        rows.append({"method": match["method"], "layer": int(match["layer"]) if own else T1_LAYER,
                     "l0": final["eval"]["l0"], "explained_variance": final["eval"]["explained_variance"],
                     "ce_delta": final["eval"].get("ce_delta")})
    return rows
