"""Gradient agreement (Amendment 1 of the improvement loop's brief, B2): how much of a gradient is signal.

At a finished run's checkpoint the KL gradient is taken on independent batches, split into two sides. For a group
size g, the mean gradient of g batches of one side is compared with the mean of g batches of the other by their
cosine: near 0 when a group's gradient is mostly noise, towards 1 as the group grows if there is a direction under
the noise. Reported for the selection numbers (thresholds or scales) and the correction separately, with the share
of gradient entries that are exactly zero. No training: the checkpoint is not changed.

(Sign agreement, which round 1 used, is not reported: it read 50% in runs that trained well.)
"""

import statistics
from pathlib import Path

import numpy as np
import torch

from lsae.data.tokens import context_order
from lsae.training.probe import CORRECTION, SELECTION

SIZES = (1, 2, 4, 8, 16, 32)


class Agreement:
    """Cosines between the group means of two sides, for every group size at once. ``add`` takes one batch's
    gradient for a side; a group of size g is the next g batches of its side, and the t-th group of side A is
    compared with the t-th of side B."""

    def __init__(self, sizes=SIZES):
        self.sizes = tuple(sizes)
        self.sums = {(g, side): None for g in self.sizes for side in "AB"}
        self.counts = {(g, side): 0 for g in self.sizes for side in "AB"}
        self.ready = {(g, side): [] for g in self.sizes for side in "AB"}
        self.cosines = {g: [] for g in self.sizes}
        self.zero = {g: [] for g in self.sizes}

    def add(self, side: str, gradient: torch.Tensor) -> None:
        gradient = gradient.detach().flatten().to("cpu", torch.float64)
        for g in self.sizes:
            key = (g, side)
            self.sums[key] = gradient.clone() if self.sums[key] is None else self.sums[key] + gradient
            self.counts[key] += 1
            if self.counts[key] == g:
                self.ready[key].append(self.sums[key])
                self.sums[key], self.counts[key] = None, 0
            a, b = self.ready[(g, "A")], self.ready[(g, "B")]
            while a and b:
                x, y = a.pop(0), b.pop(0)
                norm = float(x.norm() * y.norm())
                self.cosines[g].append(float(torch.dot(x, y)) / norm if norm > 0 else 0.0)
                self.zero[g].append((float((x == 0).double().mean()) + float((y == 0).double().mean())) / 2)

    def summary(self) -> dict:
        out = {}
        for g in self.sizes:
            values = self.cosines[g]
            if values:
                out[str(g)] = {"pairs": len(values), "cosine_mean": statistics.fmean(values),
                               "cosine_sd": statistics.stdev(values) if len(values) > 1 else None,
                               "zero_share": statistics.fmean(self.zero[g])}
        return out


def groups(mask) -> dict[str, list[str]]:
    """The trained parameters of a mask by group: its selection numbers, and its correction's matrices and offset."""
    trained = {name for name, p in mask.named_parameters() if p.requires_grad}
    out = {"selection": [name for name in SELECTION if name in trained],
           "correction": [name for name in CORRECTION.values() if name in trained]}
    return {group: names for group, names in out.items() if names}


def measure(cfg, store, mask, n_batches: int = 64, sizes=SIZES, order_seed: int | None = None) -> dict:
    """The agreement of a loaded run's KL gradient on ``n_batches`` batches of training contexts, in an order other
    than the one it trained in. Even batches go to side A, odd ones to side B."""
    rows = store.train_rows(cfg.data)
    contexts = cfg.data.batch_contexts
    seed = (cfg.data.order_seed or 0) + 1000 if order_seed is None else order_seed
    order = context_order(rows.shape[0], seed)[:n_batches * contexts]
    if len(order) < n_batches * contexts:
        raise ValueError(f"{n_batches} batches of {contexts} need {n_batches * contexts} training contexts")
    named = dict(mask.named_parameters())
    by_group = groups(mask)
    trackers = {group: Agreement(sizes) for group in by_group}
    losses = []
    for index in range(n_batches):
        picked = order[index * contexts:(index + 1) * contexts]
        tokens = torch.from_numpy(np.stack([rows[i] for i in picked]).astype(np.int64)).to(cfg.run.device)
        mask.zero_grad(set_to_none=True)
        out = mask.training_step(tokens)
        out.task_loss.backward()
        losses.append(float(out.task_loss))
        for group, names in by_group.items():
            trackers[group].add("AB"[index % 2], torch.cat([named[n].grad.flatten() for n in names]))
    mask.zero_grad(set_to_none=True)
    return {"batches": n_batches, "contexts_a_batch": contexts, "order_seed": seed, "loss": "KL from the original model, no count penalty",
            "kl_mean": statistics.fmean(losses), "entries": {g: sum(named[n].numel() for n in names) for g, names in by_group.items()},
            "groups": {group: tracker.summary() for group, tracker in trackers.items()}}


def write(run_dir: str | Path, result: dict, quick: bool = False) -> Path:
    import json

    path = Path(run_dir) / (("quick-" if quick else "") + "gradient_agreement.json")
    path.write_text(json.dumps({"run": Path(run_dir).name, **result}, indent=1) + "\n")
    return path
