"""Activations at a site, computed from token contexts with the frozen model.

A batch is a fixed number of whole contexts with their positions flattened, in file
order. The model is deterministic, so every arm that reads the same rows sees the
same activations without a cache on disk.

Two readers give the same activations. ``read_site`` asks TransformerLens; for GPT-2
small on 8 contexts of 1,024 tokens that took 103 ms on an RTX 4090, more than the
dictionary's own step. ``read_site_fused`` uses the fused forward pass of
``lsae.data.fused`` (37 ms, relative difference 1.6e-6). A source uses the fused reader
only after checking it against TransformerLens on its first batch, and says which one
it used.
"""

import re
from collections.abc import Iterator

import numpy as np
import torch

from lsae.config import SiteSection
from lsae.data import fused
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


_POINT_OF_HOOK = {hook: point for point, hook in fused.HOOKS.items() if point != "mlp_post"}
FUSED_TOLERANCE = 1e-4  # largest relative difference from TransformerLens at which the fused reader is used


def _fused_plan(model, site: SiteSection) -> dict[str, tuple[int, str]] | None:
    """Hook name -> (block, point) when the fused reader covers this model and site, else None."""
    if not fused.covers(model):
        return None
    plan = {}
    for hook in {site.input, site.target}:
        match = re.fullmatch(r"blocks\.(\d+)\.(.+)", hook)
        if match is None or match.group(2) not in _POINT_OF_HOOK:
            return None
        plan[hook] = (int(match.group(1)), _POINT_OF_HOOK[match.group(2)])
    return plan


@torch.no_grad()
def read_site_fused(model, site: SiteSection, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The activations ``read_site`` returns, from the model's weights with fused attention."""
    plan = _fused_plan(model, site)
    if plan is None:
        raise ValueError(f"the fused reader does not cover {site.input} and {site.target} on this model")
    out = fused.fused_forward(model, tokens, capture=set(plan.values()), logits=False)
    return out.captured[plan[site.input]], out.captured[plan[site.target]]


def _relative_difference(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def choose_reader(model, site: SiteSection, tokens: torch.Tensor) -> str:
    """"fused" if that reader covers the site and agrees with TransformerLens on ``tokens``."""
    if _fused_plan(model, site) is None:
        return "transformer_lens"
    fused, reference = read_site_fused(model, site, tokens), read_site(model, site, tokens)
    worst = max(_relative_difference(fast, slow) for fast, slow in zip(fused, reference))
    return "fused" if worst < FUSED_TOLERANCE else "transformer_lens"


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
        self.reader = choose_reader(model, site, self.token_batch(0)) if len(self) > 0 else "transformer_lens"

    def __len__(self) -> int:
        return len(self.order) // self.batch_contexts

    def token_batch(self, index: int) -> torch.Tensor:
        picked = self.order[index * self.batch_contexts:(index + 1) * self.batch_contexts]
        rows = np.stack([self.tokens[i] for i in picked])
        return torch.from_numpy(rows.astype(np.int64)).to(self.device)

    def __iter__(self) -> Iterator[Batch]:
        read = read_site_fused if self.reader == "fused" else read_site
        for index in range(len(self)):
            x_in, x_tgt = read(self.model, self.site, self.token_batch(index))
            flat_in = x_in[:, self.first:].reshape(-1, x_in.shape[-1])
            if self.site.input == self.site.target:
                yield Batch(x_in=flat_in, x_tgt=flat_in)
            else:
                yield Batch(x_in=flat_in, x_tgt=x_tgt[:, self.first:].reshape(-1, x_tgt.shape[-1]))


class TokenSource:
    """Batches of whole contexts as token ids, for a trainable that runs the model itself."""

    reader = "fused"  # what the trainable runs the model with; the loop sets it for a model the fused pass does not cover

    def __init__(self, tokens: np.ndarray, batch_contexts: int, device: str, order: np.ndarray | None = None):
        self.tokens = tokens
        self.order = np.arange(tokens.shape[0]) if order is None else np.asarray(order)
        self.batch_contexts = batch_contexts
        self.device = device

    def __len__(self) -> int:
        return len(self.order) // self.batch_contexts

    def __iter__(self) -> Iterator[torch.Tensor]:
        for index in range(len(self)):
            picked = self.order[index * self.batch_contexts:(index + 1) * self.batch_contexts]
            rows = np.stack([self.tokens[i] for i in picked])
            yield torch.from_numpy(rows.astype(np.int64)).to(self.device)


class MultiSiteSource:
    """Every layer's MLP input and output for whole contexts, positions flattened: [tokens, layers, width].

    For a cross-layer transcoder. Read with the fused forward pass when it agrees with
    TransformerLens on the first batch, else with TransformerLens.
    """

    def __init__(self, model, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool, device: str,
                 order: np.ndarray | None = None):
        self.model, self.tokens = model, tokens
        self.order = np.arange(tokens.shape[0]) if order is None else np.asarray(order)
        self.batch_contexts = batch_contexts
        self.first = 1 if drop_first_position else 0
        self.device = device
        self.n_layers = model.cfg.n_layers
        self.reader = self._choose() if len(self) > 0 else "transformer_lens"

    def __len__(self) -> int:
        return len(self.order) // self.batch_contexts

    def token_batch(self, index: int) -> torch.Tensor:
        picked = self.order[index * self.batch_contexts:(index + 1) * self.batch_contexts]
        rows = np.stack([self.tokens[i] for i in picked])
        return torch.from_numpy(rows.astype(np.int64)).to(self.device)

    @torch.no_grad()
    def _read(self, tokens: torch.Tensor, reader: str) -> tuple[torch.Tensor, torch.Tensor]:
        """[contexts, positions, layers, width] for the inputs and for the outputs."""
        if reader == "fused":
            points = {(layer, point) for layer in range(self.n_layers) for point in ("ln2_normalized", "mlp_out")}
            got = fused.fused_forward(self.model, tokens, capture=points, logits=False).captured
            return (torch.stack([got[layer, "ln2_normalized"] for layer in range(self.n_layers)], dim=2),
                    torch.stack([got[layer, "mlp_out"] for layer in range(self.n_layers)], dim=2))
        names = [f"blocks.{layer}.{hook}" for layer in range(self.n_layers) for hook in ("ln2.hook_normalized", "hook_mlp_out")]
        _, cache = self.model.run_with_cache(tokens, names_filter=names, return_type=None)
        return (torch.stack([cache[f"blocks.{layer}.ln2.hook_normalized"] for layer in range(self.n_layers)], dim=2),
                torch.stack([cache[f"blocks.{layer}.hook_mlp_out"] for layer in range(self.n_layers)], dim=2))

    def _choose(self) -> str:
        if not fused.covers(self.model):
            return "transformer_lens"
        tokens = self.token_batch(0)
        worst = max(_relative_difference(fast, slow)
                    for fast, slow in zip(self._read(tokens, "fused"), self._read(tokens, "transformer_lens")))
        return "fused" if worst < FUSED_TOLERANCE else "transformer_lens"

    def batch(self, tokens: torch.Tensor) -> Batch:
        x_in, x_tgt = self._read(tokens, self.reader)
        return Batch(x_in=x_in[:, self.first:].flatten(0, 1), x_tgt=x_tgt[:, self.first:].flatten(0, 1))

    def __iter__(self) -> Iterator[Batch]:
        for index in range(len(self)):
            yield self.batch(self.token_batch(index))
