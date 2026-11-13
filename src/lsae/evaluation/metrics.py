"""Evaluation of anything that maps a site's input to a reconstruction of its target.

Reported on a held-out split:

- realised L0, MSE per element, and explained variance as
  ``1 - sum ||y - y_hat||^2 / sum ||y - mean(y)||^2`` with the mean taken over the
  whole evaluation set;
- the model's next-token loss with the reconstruction spliced in at the target site,
  next to the unmodified model and to zero-ablation of the same site;
- the firing frequency of every unit: histogram, dead and dense fractions.

When the first position is excluded it is neither reconstructed, nor replaced in the
spliced runs, nor counted in the loss.
"""

import numpy as np
import torch

from lsae.config import SiteSection
from lsae.data.activations import read_site

DENSE_FREQUENCY = 0.1
HISTOGRAM_EDGES = [-8.0 + 0.5 * i for i in range(17)]  # log10 firing frequency, -8 to 0


def _loss_per_token(model, tokens: torch.Tensor, first: int, hooks=()) -> torch.Tensor:
    loss = model.run_with_hooks(tokens, return_type="loss", loss_per_token=True, fwd_hooks=list(hooks))
    return loss[:, first:]  # entry t is the loss of predicting token t + 1 from position t


@torch.no_grad()
def evaluate(model, reconstructor, tokens: np.ndarray, site: SiteSection, batch_contexts: int,
             drop_first_position: bool, spliced_loss: bool, device: str) -> dict:
    first = 1 if drop_first_position else 0
    n_batches = tokens.shape[0] // batch_contexts
    sse = 0.0
    sum_sq = 0.0
    sum_y = None
    n_tokens = 0
    active = 0.0
    fires = None
    ce = {"clean": 0.0, "spliced": 0.0, "zero": 0.0}
    n_loss = 0

    for index in range(n_batches):
        rows = tokens[index * batch_contexts:(index + 1) * batch_contexts]
        batch = torch.from_numpy(np.array(rows, dtype=np.int64)).to(device)
        x_in, x_tgt = read_site(model, site, batch)
        shape = x_tgt[:, first:].shape
        y = x_tgt[:, first:].reshape(-1, shape[-1])
        y_hat, acts = reconstructor.reconstruct(x_in[:, first:].reshape(-1, x_in.shape[-1]))

        # sums are taken in float32 on the device and accumulated in Python floats (MPS has no float64)
        sse += (y - y_hat).pow(2).sum().item()
        sum_sq += y.pow(2).sum().item()
        batch_sum = y.sum(0).cpu().double()
        sum_y = batch_sum if sum_y is None else sum_y + batch_sum
        n_tokens += y.shape[0]
        # Counted on the CPU. Summed on a laptop's GPU while another job shared it, the same activations
        # gave counts up to 2% too high (2026-11-12), with the squared error unaffected.
        fired = acts.cpu() != 0
        active += int(fired.sum())
        fires = fired.sum(0) if fires is None else fires + fired.sum(0)

        if spliced_loss:
            replacement = y_hat.reshape(shape).to(x_tgt.dtype)

            def splice(value, hook, replacement=replacement):
                value[:, first:] = replacement
                return value

            def ablate(value, hook):
                value[:, first:] = 0.0
                return value

            clean = _loss_per_token(model, batch, first)
            ce["clean"] += clean.sum().item()
            ce["spliced"] += _loss_per_token(model, batch, first, [(site.target, splice)]).sum().item()
            ce["zero"] += _loss_per_token(model, batch, first, [(site.target, ablate)]).sum().item()
            n_loss += clean.numel()

    mean_y = sum_y / n_tokens
    total_variance = sum_sq - n_tokens * mean_y.pow(2).sum().item()
    frequency = fires.double() / n_tokens
    fired_units = frequency[frequency > 0]
    counts, _ = np.histogram(np.log10(fired_units.numpy()), bins=HISTOGRAM_EDGES)
    out = {
        "tokens": n_tokens,
        "l0": active / n_tokens,
        "mse": sse / (n_tokens * y.shape[-1]),
        "fvu": sse / total_variance,
        "explained_variance": 1.0 - sse / total_variance,
        "dead_frac": float((frequency == 0).double().mean()),
        "dense_frac": float((frequency > DENSE_FREQUENCY).double().mean()),
        "frequency_histogram": {"log10_edges": HISTOGRAM_EDGES, "counts": counts.tolist()},
    }
    if spliced_loss:
        clean, spliced, zero = (ce[key] / n_loss for key in ("clean", "spliced", "zero"))
        out.update({
            "ce_clean": clean,
            "ce_spliced": spliced,
            "ce_zero": zero,
            "ce_delta": spliced - clean,
            "ce_recovered": (zero - spliced) / (zero - clean),
        })
    return out
