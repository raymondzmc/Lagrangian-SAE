"""Evaluation of a cross-layer transcoder on a language model, on held-out text.

Per layer, the fraction of variance unexplained is the summed squared error over the
summed squared distance of the targets from their mean, both over the whole evaluation
set; the overall figure is the mean over layers, as in Cross-Layer TopK. Also the number
of active latents per token, in total and by layer, and the share of latents that never
fired on the evaluation set.
"""

import math

import numpy as np
import torch

from lsae.data.activations import MultiSiteSource
from lsae.evaluation.metrics import _log_probs_and_loss


@torch.no_grad()
def evaluate_clt(model, transcoder, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool,
                 device: str, spliced_loss: bool = False) -> dict:
    """With ``spliced_loss``: also the model's next-token loss with every MLP's output replaced, from the first
    position scored on, by its reconstruction from the clean run's MLP inputs, and KL(model || that model). The
    reconstructions are not fed forward into later layers' inputs: a gate that selects across layers, as top-k
    does, could not be applied layer by layer."""
    source = MultiSiteSource(model, tokens, batch_contexts, drop_first_position, device)
    first = source.first
    n_layers = transcoder.n_layers
    sse = torch.zeros(n_layers, dtype=torch.float64)
    sum_sq = torch.zeros(n_layers, dtype=torch.float64)
    sum_y = None
    active = torch.zeros(n_layers, dtype=torch.float64)
    fired = None
    n_tokens = 0
    ce = {"clean": 0.0, "spliced": 0.0}
    kl, n_loss, n_kl = 0.0, 0, 0
    for index in range(len(source)):
        token_batch = source.token_batch(index)
        batch = source.batch(token_batch)
        if hasattr(transcoder, "reconstruct_targets"):
            y_hat, acts = transcoder.reconstruct_targets(batch)
        else:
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
        if spliced_loss:
            replacement = y_hat.reshape(token_batch.shape[0], -1, n_layers, y_hat.shape[-1])

            def splice(value, hook, layer):
                value[:, first:] = replacement[:, :, layer].to(value.dtype)
                return value

            hooks = [(f"blocks.{layer}.hook_mlp_out", lambda value, hook, layer=layer: splice(value, hook, layer))
                     for layer in range(n_layers)]
            clean_log_probs, clean = _log_probs_and_loss(model, token_batch, first)
            spliced_log_probs, spliced = _log_probs_and_loss(model, token_batch, first, hooks)
            ce["clean"] += clean.sum().item()
            ce["spliced"] += spliced.sum().item()
            n_loss += clean.numel()
            divergence = (clean_log_probs.exp() * (clean_log_probs - spliced_log_probs)).sum(-1)
            kl += divergence.sum().item()
            n_kl += divergence.numel()
            del clean_log_probs, spliced_log_probs, divergence
    variance = sum_sq - sum_y.pow(2).sum(-1) / n_tokens  # sum of squared distances from the mean, per layer
    fvu = (sse / variance).tolist()
    l0 = (active / n_tokens).tolist()
    out = {
        "tokens": n_tokens,
        "fvu": sum(fvu) / n_layers,
        "fvu_per_layer": fvu,
        "l0": sum(l0),
        "l0_per_layer": l0,
        "dead_frac": float((~fired).float().mean()),
    }
    if spliced_loss:
        out.update({"ce_clean": ce["clean"] / n_loss, "ce_spliced": ce["spliced"] / n_loss,
                    "ce_delta": (ce["spliced"] - ce["clean"]) / n_loss, "kl": kl / n_kl})
    return out


LOG_LOW, LOG_HIGH = math.log(1e-7), math.log(1e4)  # the range of activations and scores the histograms cover
LATENT_BINS = 1024   # per latent: steps of 2.5% in the activation
SCORE_BINS = 400000  # for the one threshold on the score


def _bin(values: torch.Tensor, bins: int) -> torch.Tensor:
    width = (LOG_HIGH - LOG_LOW) / bins
    return ((values.clamp(min=1e-30).log() - LOG_LOW) / width).floor().clamp(0, bins - 1).long()


def _from_the_top(histogram: torch.Tensor, wanted: torch.Tensor) -> torch.Tensor:
    """Per row of ``histogram`` ([rows, bins], counts by log-spaced bin): the value above which ``wanted`` of the
    row's entries lie, interpolated inside its bin on the log scale; infinite where nothing is wanted."""
    bins = histogram.shape[1]
    width = (LOG_HIGH - LOG_LOW) / bins
    above = histogram.flip(1).cumsum(1).flip(1)                      # entries in this bin or a higher one
    index = (above >= wanted[:, None]).sum(1) - 1                    # the highest bin at which enough lie at or above it
    index = index.clamp(min=0)
    row = torch.arange(histogram.shape[0], device=histogram.device)
    in_bin = histogram[row, index].clamp(min=1)
    higher = above[row, index] - histogram[row, index]
    share = ((wanted - higher) / in_bin).clamp(0, 1)                 # how far down into the bin to go
    value = torch.exp(LOG_LOW + width * (index + 1 - share))
    return torch.where(wanted > 0, value, torch.full_like(value, float("inf")))


@torch.no_grad()
def calibrate_gates(transcoder, batches, chunk_tokens: int = 512) -> dict:
    """Two gates for a cross-layer BatchTopK transcoder that need no batch at inference, set on ``batches``:

    - "quantile": a threshold per latent on its activation, at which it fires on these batches as often as the
      trained selection over each batch made it fire;
    - "global": one threshold on the score, at which the total count on these batches is the budget.

    Both are read off histograms with log-spaced bins. ``batches`` may be any iterable and is read one batch at a
    time; a batch's histograms are filled ``chunk_tokens`` tokens at a time. (Held as a list on the GPU, the 200
    contexts this is used with are about 15 GB of activations, and the first version of this function, which did
    that, ran out of memory on every stage 5 machine on 2026-11-16.)"""
    n_layers, n = transcoder.n_layers, transcoder.n
    device = transcoder.W_enc.device
    kept = torch.zeros(n_layers * n, dtype=torch.float64, device=device)
    per_latent = torch.zeros(n_layers * n * LATENT_BINS, dtype=torch.float64, device=device)
    scores = torch.zeros(SCORE_BINS, dtype=torch.float64, device=device)
    offsets = (torch.arange(n_layers * n, device=device) * LATENT_BINS)[None]
    norms = transcoder.decoder_norms().flatten()[None]
    n_tokens = 0
    before = transcoder.inference_gate
    transcoder.inference_gate = "batch"
    try:
        for batch in batches:
            _, acts = transcoder.reconstruct(batch.x_in)                       # the trained selection, over the whole batch
            kept += (acts != 0).flatten(1).sum(0)
            del acts
            for start in range(0, batch.x_in.shape[0], chunk_tokens):
                rectified = torch.relu(transcoder._pre(batch.x_in[start:start + chunk_tokens])).flatten(1)  # [tokens, layers * latents]
                positive = rectified > 0
                per_latent += torch.bincount((_bin(rectified, LATENT_BINS) + offsets)[positive], minlength=per_latent.numel())
                scores += torch.bincount(_bin((rectified * norms)[positive], SCORE_BINS), minlength=SCORE_BINS)
                del rectified, positive
            n_tokens += batch.x_in.shape[0]
    finally:
        transcoder.inference_gate = before
    quantile = _from_the_top(per_latent.view(n_layers * n, LATENT_BINS), kept).view(n_layers, n).float()
    budget = torch.tensor([float(transcoder.cfg.activation.k * n_tokens)], dtype=torch.float64, device=device)
    return {"quantile": quantile, "global": float(_from_the_top(scores[None], budget)), "tokens": n_tokens}
