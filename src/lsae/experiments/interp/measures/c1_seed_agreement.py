"""C1 of the registered list: do independent training runs agree on what is kept? Descriptive, and the gate for any
claim about single units of the learned mask.

For each arm at 64 and 128 a layer, with its three seeds (42, 0, 1) loaded together and run on the same tokens:

- ``kept_overlap``: of the firings kept by either of two seeds, the share kept by both (intersection over union),
  pooled over the text; the mean over the three pairs of seeds, and by layer.
- ``usage_correlation``: the rank correlation over units of how often two seeds keep each unit.
- for the method, ``threshold_correlation``: the rank correlation of the learned thresholds between two seeds, pooled
  over layers and by layer.

Top-k's selection is a fixed rule, so its seeds differ only through what their corrections do to later layers' inputs:
its overlap is the ceiling an arm with trained thresholds is read against.
"""

from itertools import combinations

import numpy as np
import torch

from lsae.experiments.interp import assets, pool
from lsae.experiments.interp.passes import signs, sparse_pass

SEEDS = (42, 0, 1)
ARMS = ("method", "topk", "cutoff", "m2", "band")
CONTEXTS = 256


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    ra, rb = np.argsort(np.argsort(a, kind="stable")), np.argsort(np.argsort(b, kind="stable"))
    return float(np.corrcoef(ra, rb)[0, 1])


@torch.no_grad()
def agreement(arms: list, rows: np.ndarray, batch_contexts: int) -> dict:
    """The arms are one condition's runs of different seeds."""
    first, layers, neurons = arms[0].first, arms[0].n_layers, arms[0].n_neurons
    device = arms[0].ready().baseline.device
    pairs = list(combinations(range(len(arms)), 2))
    both = torch.zeros(len(pairs), layers, dtype=torch.float64, device=device)
    either = torch.zeros_like(both)
    usage = torch.zeros(len(arms), layers, neurons, 2, dtype=torch.float64, device=device)
    for batch in pool.batches(rows, batch_contexts, device):
        done = [sparse_pass(arm.ready(), batch, record=True) for arm in arms]
        for layer in range(layers):
            kept = [d.kept[layer][:, first:] for d in done]
            for index, arm in enumerate(arms):
                below = signs(done[index].raw[layer][:, first:], arm.ready().baseline[layer]).bool()
                usage[index, layer, :, 0] += (kept[index] & ~below).sum((0, 1))
                usage[index, layer, :, 1] += (kept[index] & below).sum((0, 1))
            for at, (i, j) in enumerate(pairs):
                both[at, layer] += (kept[i] & kept[j]).sum()
                either[at, layer] += (kept[i] | kept[j]).sum()
    overlap = (both.sum(1) / either.sum(1).clamp(min=1)).cpu().numpy()
    by_layer = (both / either.clamp(min=1)).mean(0).cpu().numpy()
    used = usage.flatten(1).cpu().numpy()
    return {"kept_overlap": float(overlap.mean()), "kept_overlap_by_pair": overlap.tolist(), "kept_overlap_by_layer": by_layer.tolist(),
            "usage_correlation": float(np.mean([rank_correlation(used[i], used[j]) for i, j in pairs]))}


def thresholds(arms: list) -> dict:
    values = [arm.ready().threshold.detach().cpu().numpy() for arm in arms]
    pairs = list(combinations(range(len(arms)), 2))
    layers = values[0].shape[0]
    return {"threshold_correlation": float(np.mean([rank_correlation(values[i].ravel(), values[j].ravel()) for i, j in pairs])),
            "threshold_correlation_by_layer": [float(np.mean([rank_correlation(values[i][l], values[j][l]) for i, j in pairs]))
                                               for l in range(layers)]}


def run(ctx) -> dict:
    rows = ctx.rows("usage")[:CONTEXTS]
    out = {"seeds": list(SEEDS), "contexts": int(len(rows)), "conditions": {}, "not_scored": []}
    for count in assets.COUNTS:
        for arm in ARMS:
            found = [assets.find(ctx.test, arm, count, seed, ctx.runs) for seed in SEEDS]
            key = f"{arm}@{count}"
            if sum(run is not None for run in found) < 2:
                out["not_scored"].append({"condition": key, "seeds_with_a_checkpoint": [s for s, r in zip(SEEDS, found) if r is not None]})
                continue
            loaded = [assets.at_count(run, ctx.model, key) for run in found if run is not None]
            read = agreement(loaded, rows, ctx.batch_contexts)
            read["seeds"] = [s for s, r in zip(SEEDS, found) if r is not None]
            if arm == "method":
                read.update(thresholds(loaded))
            out["conditions"][key] = read
            del loaded
    return out
