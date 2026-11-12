"""Evaluation of a cross-layer transcoder on a language model, on held-out text.

Per layer, the fraction of variance unexplained is the summed squared error over the
summed squared distance of the targets from their mean, both over the whole evaluation
set; the overall figure is the mean over layers, as in Cross-Layer TopK. Also the number
of active latents per token, in total and by layer, and the share of latents that never
fired on the evaluation set.
"""

import numpy as np
import torch

from lsae.data.activations import MultiSiteSource


@torch.no_grad()
def evaluate_clt(model, transcoder, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool,
                 device: str) -> dict:
    source = MultiSiteSource(model, tokens, batch_contexts, drop_first_position, device)
    n_layers = transcoder.n_layers
    sse = torch.zeros(n_layers, dtype=torch.float64)
    sum_sq = torch.zeros(n_layers, dtype=torch.float64)
    sum_y = None
    active = torch.zeros(n_layers, dtype=torch.float64)
    fired = None
    n_tokens = 0
    for batch in source:
        y_hat, acts = transcoder.reconstruct(batch.x_in)
        y = batch.x_tgt
        sse += (y - y_hat).pow(2).sum((0, 2)).double().cpu()
        sum_sq += y.pow(2).sum((0, 2)).double().cpu()
        batch_sum = y.sum(0).double().cpu()  # [layers, width]
        sum_y = batch_sum if sum_y is None else sum_y + batch_sum
        on = acts != 0
        active += on.sum((0, 2)).double().cpu()
        fired = on.any(0) if fired is None else fired | on.any(0)
        n_tokens += y.shape[0]
    variance = sum_sq - sum_y.pow(2).sum(-1) / n_tokens  # sum of squared distances from the mean, per layer
    fvu = (sse / variance).tolist()
    l0 = (active / n_tokens).tolist()
    return {
        "tokens": n_tokens,
        "fvu": sum(fvu) / n_layers,
        "fvu_per_layer": fvu,
        "l0": sum(l0),
        "l0_per_layer": l0,
        "dead_frac": float((~fired).float().mean()),
    }
