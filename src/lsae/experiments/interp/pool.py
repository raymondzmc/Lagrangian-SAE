"""Every unit's usage in every arm, and the pool of units scored in all of them.

A unit is (layer, neuron, sign): sign 0 is the neuron's firings above its off value, 1 those below. ``usage`` counts
each unit's kept firings on some text in one arm's sparse model (a census: every unit, every scored token). ``draw``
makes one pool for a set of arms: in each layer the same number of draws, with replacement, with probability
proportional to the unit's mean share of the layer's usage across the arms (each arm weighing the same). Drawing with
replacement keeps the weights exact: a draw's weight for an arm's usage-weighted mean is that arm's usage of the unit
over the probability it was drawn with.
"""

import numpy as np
import torch

from lsae.experiments.interp.passes import signs, sparse_pass


def batches(rows: np.ndarray, batch_contexts: int, device) -> list[torch.Tensor]:
    return [torch.from_numpy(np.array(rows[i:i + batch_contexts], dtype=np.int64)).to(device)
            for i in range(0, rows.shape[0] - batch_contexts + 1, batch_contexts)]


@torch.no_grad()
def usage(arm, rows: np.ndarray, batch_contexts: int) -> dict:
    """Kept firings of every unit on ``rows`` (positions from the arm's first scored one): ``counts``
    [layers, neurons, 2] and the number of tokens scored."""
    mask = arm.ready()
    device = mask.baseline.device
    counts = torch.zeros(mask.n_layers, mask.n_neurons, 2, dtype=torch.float64, device=device)
    tokens = 0
    for batch in batches(rows, batch_contexts, device):
        done = sparse_pass(arm.ready(), batch, record=True)
        for layer, (raw, keep) in enumerate(zip(done.raw, done.kept)):
            keep = keep[:, arm.first:]
            below = signs(raw[:, arm.first:], mask.baseline[layer]).bool()
            counts[layer, :, 0] += (keep & ~below).sum((0, 1))
            counts[layer, :, 1] += (keep & below).sum((0, 1))
        tokens += batch.shape[0] * (batch.shape[1] - arm.first)
    return {"counts": counts.cpu().numpy(), "tokens": tokens}


def probabilities(usages: dict[str, np.ndarray], exclude: np.ndarray | None = None) -> np.ndarray:
    """What a draw in each layer is made with, [layers, neurons * 2] (a unit at ``neuron * 2 + sign``), each layer
    summing to 1: the mean over arms of the unit's share of that arm's usage in the layer. ``exclude`` ([m, 3] units)
    are given probability 0."""
    shares = []
    for counts in usages.values():
        flat = counts.reshape(counts.shape[0], -1).astype(np.float64)
        shares.append(flat / np.maximum(flat.sum(1, keepdims=True), 1e-300))
    q = np.mean(shares, axis=0)
    if exclude is not None and len(exclude):
        q[exclude[:, 0], exclude[:, 1] * 2 + exclude[:, 2]] = 0.0
    return q / np.maximum(q.sum(1, keepdims=True), 1e-300)


def draw(usages: dict[str, np.ndarray], per_layer: int, seed: int, exclude: np.ndarray | None = None) -> dict:
    """The pool: ``units`` [layers * per_layer, 3] (layer, neuron, sign), in draw order, and ``q`` the probability each
    was drawn with within its layer. The same unit can be drawn more than once."""
    q = probabilities(usages, exclude)
    layers = next(iter(usages.values())).shape[0]
    generator = np.random.default_rng(seed)
    units, probability = [], []
    for layer in range(layers):
        picks = generator.choice(q.shape[1], size=per_layer, replace=True, p=q[layer])
        units += [(layer, int(p // 2), int(p % 2)) for p in picks]
        probability += q[layer, picks].tolist()
    return {"units": np.array(units, dtype=np.int64), "q": np.array(probability), "per_layer": per_layer, "seed": seed}


def usage_of(counts: np.ndarray, units: np.ndarray) -> np.ndarray:
    """An arm's usage of each drawn unit."""
    return counts[units[:, 0], units[:, 1], units[:, 2]].astype(np.float64)
