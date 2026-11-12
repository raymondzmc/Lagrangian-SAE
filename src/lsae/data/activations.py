"""Activations at a site, computed from token contexts with the frozen model.

A batch is a fixed number of whole contexts with their positions flattened, in file
order. The model is deterministic, so every arm that reads the same rows sees the
same activations without a cache on disk.

Two readers give the same activations. ``read_site`` asks TransformerLens, which builds
every attention pattern (contexts x heads x positions x positions) and masks and
normalises it in separate passes; for GPT-2 small on 8 contexts of 1,024 tokens that
took 103 ms on an RTX 4090, more than the dictionary's own step. ``read_site_fused``
computes the same blocks from the model's own weights with PyTorch's fused attention
(37 ms, relative difference 1.6e-6). A source uses the fused reader only after checking
it against TransformerLens on its first batch, and says which one it used.
"""

import re
from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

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


_FUSED_HOOKS = ("hook_resid_pre", "ln2.hook_normalized", "hook_mlp_out")
_ACTIVATIONS = {"gelu": F.gelu, "gelu_new": lambda x: F.gelu(x, approximate="tanh"), "relu": F.relu}
FUSED_TOLERANCE = 1e-4  # largest relative difference from TransformerLens at which the fused reader is used


def _fused_plan(model, site: SiteSection) -> dict[str, tuple[int, str]] | None:
    """Hook name -> (block, point) when the fused reader covers this model and site, else None."""
    cfg = model.cfg
    plain = (cfg.normalization_type in ("LN", "LNPre") and cfg.act_fn in _ACTIVATIONS
             and cfg.positional_embedding_type == "standard" and cfg.attention_dir == "causal"
             and not cfg.attn_only and cfg.use_attn_scale and not getattr(cfg, "gated_mlp", False)
             and getattr(cfg, "n_key_value_heads", None) is None and not cfg.use_local_attn)
    if not plain:
        return None
    plan = {}
    for hook in {site.input, site.target}:
        match = re.fullmatch(r"blocks\.(\d+)\.(.+)", hook)
        if match is None or match.group(2) not in _FUSED_HOOKS:
            return None
        plan[hook] = (int(match.group(1)), match.group(2))
    return plan


def _layer_norm(module, x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x - x.mean(-1, keepdim=True)
    x = x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    if hasattr(module, "w"):  # a full layer norm; a folded one has no scale or shift left
        x = x * module.w + module.b
    return x


@torch.no_grad()
def read_site_fused(model, site: SiteSection, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The activations ``read_site`` returns, from the model's weights with fused attention."""
    plan = _fused_plan(model, site)
    if plan is None:
        raise ValueError(f"the fused reader does not cover {site.input} and {site.target} on this model")
    wanted = {where: hook for hook, where in plan.items()}
    found: dict[str, torch.Tensor] = {}
    act = _ACTIVATIONS[model.cfg.act_fn]
    eps = model.cfg.eps

    x = model.W_E[tokens] + model.W_pos[: tokens.shape[1]]
    for index, block in enumerate(model.blocks):
        if (index, "hook_resid_pre") in wanted:
            found[wanted[index, "hook_resid_pre"]] = x
        if len(found) == len(plan):
            break
        attn = block.attn
        h = _layer_norm(block.ln1, x, eps)
        q = torch.einsum("bpd,hde->bhpe", h, attn.W_Q) + attn.b_Q[None, :, None, :]
        k = torch.einsum("bpd,hde->bhpe", h, attn.W_K) + attn.b_K[None, :, None, :]
        v = torch.einsum("bpd,hde->bhpe", h, attn.W_V) + attn.b_V[None, :, None, :]
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + torch.einsum("bhpe,hed->bpd", z, attn.W_O) + attn.b_O
        h = _layer_norm(block.ln2, x, eps)
        if (index, "ln2.hook_normalized") in wanted:
            found[wanted[index, "ln2.hook_normalized"]] = h
        mlp_out = act(h @ block.mlp.W_in + block.mlp.b_in) @ block.mlp.W_out + block.mlp.b_out
        if (index, "hook_mlp_out") in wanted:
            found[wanted[index, "hook_mlp_out"]] = mlp_out
        if len(found) == len(plan):
            break
        x = x + mlp_out
    return found[site.input], found[site.target]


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
