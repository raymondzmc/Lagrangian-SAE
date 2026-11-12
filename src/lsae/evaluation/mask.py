"""Evaluation of a neuron mask against the unmodified model, on held-out text.

- KL divergence from the unmodified model's next-token distribution to the masked model's;
- next-token loss of both and the increase;
- how often the two agree on the most likely next token;
- the number of neurons kept per token, in total and by layer.

Positions before the first scored one are masked like the rest but not scored. The loss
needs a next token, so it leaves out each context's last position; the other measures
include it.
"""

import numpy as np
import torch

from lsae.data.fused import fused_forward


@torch.no_grad()
def evaluate_mask(model, mask, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool,
                  device: str) -> dict:
    first = 1 if drop_first_position else 0
    n_layers = mask.n_layers
    kl = agree = 0.0
    ce = {"clean": 0.0, "masked": 0.0}
    per_layer = torch.zeros(n_layers, dtype=torch.float64)
    n_tokens = n_loss = 0

    for index in range(tokens.shape[0] // batch_contexts):
        rows = tokens[index * batch_contexts:(index + 1) * batch_contexts]
        batch = torch.from_numpy(np.array(rows, dtype=np.int64)).to(device)
        clean = fused_forward(model, batch).logits.log_softmax(-1)
        logits, counts = mask.masked_logits(batch)
        masked = logits.log_softmax(-1)

        kl += (clean.exp() * (clean - masked)).sum(-1)[:, first:].sum().item()
        agree += (clean.argmax(-1) == masked.argmax(-1))[:, first:].sum().item()
        per_layer += counts[:, first:].sum((0, 1)).double().cpu()
        n_tokens += batch.shape[0] * (batch.shape[1] - first)

        target = batch[:, 1:].unsqueeze(-1)  # position t predicts token t + 1
        for name, log_probs in (("clean", clean), ("masked", masked)):
            ce[name] += -log_probs[:, :-1].gather(-1, target).squeeze(-1)[:, first:].sum().item()
        n_loss += batch.shape[0] * (batch.shape[1] - 1 - first)

    active_per_layer = (per_layer / n_tokens).tolist()
    active = sum(active_per_layer)
    ce_clean, ce_masked = ce["clean"] / n_loss, ce["masked"] / n_loss
    return {
        "tokens": n_tokens,
        "kl": kl / n_tokens,
        "ce_clean": ce_clean,
        "ce_masked": ce_masked,
        "ce_delta": ce_masked - ce_clean,
        "top1_agreement": agree / n_tokens,
        "active": active,
        "active_frac": active / (n_layers * mask.n_neurons),
        "active_per_layer": active_per_layer,
    }
