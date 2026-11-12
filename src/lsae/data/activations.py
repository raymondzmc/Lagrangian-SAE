"""Activations at a site, computed from token contexts with the frozen model.

A batch is a fixed number of whole contexts with their positions flattened, in file
order. The model is deterministic, so every arm that reads the same rows sees the
same activations without a cache on disk.
"""

import re
from collections.abc import Iterator

import numpy as np
import torch

from lsae.config import SiteSection
from lsae.trainables.base import Batch


def _layer_of(hook: str) -> int:
    match = re.match(r"blocks\.(\d+)\.", hook)
    if match is None:
        raise KeyError(f"cannot read a layer index from hook {hook!r}")
    return int(match.group(1))


def _check_hooks(model, site: SiteSection) -> None:
    for hook in (site.input, site.target):
        if hook not in model.hook_dict:
            raise KeyError(f"model has no hook {hook!r}")


def stop_layer(site: SiteSection) -> int:
    """First block that does not need to run to produce both hooks."""
    return max(_layer_of(site.input), _layer_of(site.target)) + 1


@torch.no_grad()
def read_site(model, site: SiteSection, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Activations at the input and target hooks, shape [contexts, positions, width]."""
    names = [site.input] if site.input == site.target else [site.input, site.target]
    _, cache = model.run_with_cache(tokens, names_filter=names, stop_at_layer=stop_layer(site),
                                    return_type=None)
    return cache[site.input], cache[site.target]


def site_widths(model, site: SiteSection) -> tuple[int, int]:
    _check_hooks(model, site)
    probe = torch.zeros((1, 2), dtype=torch.long, device=next(model.parameters()).device)
    x_in, x_tgt = read_site(model, site, probe)
    return x_in.shape[-1], x_tgt.shape[-1]


class ActivationSource:
    def __init__(self, model, site: SiteSection, tokens: np.ndarray, batch_contexts: int,
                 drop_first_position: bool, device: str, order: np.ndarray | None = None):
        _check_hooks(model, site)
        self.model, self.site, self.tokens = model, site, tokens
        self.order = np.arange(tokens.shape[0]) if order is None else np.asarray(order)
        self.batch_contexts = batch_contexts
        self.first = 1 if drop_first_position else 0
        self.device = device

    def __len__(self) -> int:
        return len(self.order) // self.batch_contexts

    def token_batch(self, index: int) -> torch.Tensor:
        picked = self.order[index * self.batch_contexts:(index + 1) * self.batch_contexts]
        rows = np.stack([self.tokens[i] for i in picked])
        return torch.from_numpy(rows.astype(np.int64)).to(self.device)

    def __iter__(self) -> Iterator[Batch]:
        for index in range(len(self)):
            x_in, x_tgt = read_site(self.model, self.site, self.token_batch(index))
            flat_in = x_in[:, self.first:].reshape(-1, x_in.shape[-1])
            if self.site.input == self.site.target:
                yield Batch(x_in=flat_in, x_tgt=flat_in)
            else:
                yield Batch(x_in=flat_in, x_tgt=x_tgt[:, self.first:].reshape(-1, x_tgt.shape[-1]))
