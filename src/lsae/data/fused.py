"""A forward pass of a GPT-2-style model from its TransformerLens weights, with fused attention.

TransformerLens builds every attention pattern (contexts x heads x positions x positions)
and masks and normalises it in separate passes; for GPT-2 small on 8 contexts of 1,024
tokens that is two thirds of the time to reach layer 8. This pass computes the same blocks
with PyTorch's ``scaled_dot_product_attention`` and gives the same activations to about
1e-6 in relative terms. It can

- return the logits,
- capture activations at named points of any block, and
- replace a block's neuron activations with a function of them (a mask, for T3), with
  gradients flowing through whatever that function depends on, and
- replace a block's MLP output with a function of the MLP's input and that output (a linear
  correction, plan of 2026-11-17). The input given is what the MLP reads: the block's second
  norm applied to the residual stream (TransformerLens's ``ln2.hook_normalized``, which in
  version 2.16 comes after the norm's weight and bias).

Nothing here decides whether to trust it: ``lsae.data.activations`` checks it against
TransformerLens on real data before using it.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

# point name -> the TransformerLens hook that holds the same activation, relative to its block
HOOKS = {"resid_pre": "hook_resid_pre", "ln2_normalized": "ln2.hook_normalized",
         "mlp_post": "mlp.hook_post", "mlp_out": "hook_mlp_out"}
ACTIVATIONS = {"gelu": F.gelu, "gelu_new": lambda x: F.gelu(x, approximate="tanh"), "relu": F.relu}


@dataclass
class Forward:
    logits: torch.Tensor | None
    captured: dict = field(default_factory=dict)  # (block, point) -> activation
    blocks_run: int = 0


def covers(model) -> bool:
    """Whether the model is of the plain kind this pass reproduces."""
    cfg = model.cfg
    return bool(cfg.normalization_type in ("LN", "LNPre") and cfg.act_fn in ACTIVATIONS
                and cfg.positional_embedding_type == "standard" and cfg.attention_dir == "causal"
                and not cfg.attn_only and cfg.use_attn_scale and not getattr(cfg, "gated_mlp", False)
                and getattr(cfg, "n_key_value_heads", None) is None and not cfg.use_local_attn)


def layer_norm(module, x: torch.Tensor, eps: float) -> torch.Tensor:
    x = x - x.mean(-1, keepdim=True)
    x = x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    if hasattr(module, "w"):  # a full layer norm; a folded one has no scale or shift left
        x = x * module.w + module.b
    return x


def fused_forward(model, tokens: torch.Tensor, *, capture=frozenset(),
                  mlp_post: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
                  mlp_out: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
                  logits: bool = True) -> Forward:
    """Run the model on ``tokens`` ([contexts, positions]).

    ``capture`` is a set of (block, point) with point one of ``HOOKS``. ``mlp_post(block,
    activations)`` returns what the block's output projection should read instead of its
    neuron activations; a captured ``mlp_post`` is the value after that replacement.
    Without ``logits`` the pass stops as soon as everything asked for has been captured.
    """
    if not covers(model):
        raise ValueError("the fused forward pass does not cover this model's configuration")
    unknown = {point for _, point in capture} - set(HOOKS)
    if unknown:
        raise ValueError(f"unknown capture points {sorted(unknown)}")
    act = ACTIVATIONS[model.cfg.act_fn]
    eps = model.cfg.eps
    out = Forward(logits=None)

    def done() -> bool:
        return not logits and len(out.captured) == len(capture)

    x = model.W_E[tokens] + model.W_pos[: tokens.shape[1]]
    for index, block in enumerate(model.blocks):
        if (index, "resid_pre") in capture:
            out.captured[index, "resid_pre"] = x
        if done():
            break
        out.blocks_run += 1
        attn = block.attn
        h = layer_norm(block.ln1, x, eps)
        q = torch.einsum("bpd,hde->bhpe", h, attn.W_Q) + attn.b_Q[None, :, None, :]
        k = torch.einsum("bpd,hde->bhpe", h, attn.W_K) + attn.b_K[None, :, None, :]
        v = torch.einsum("bpd,hde->bhpe", h, attn.W_V) + attn.b_V[None, :, None, :]
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + torch.einsum("bhpe,hed->bpd", z, attn.W_O) + attn.b_O
        h = layer_norm(block.ln2, x, eps)
        if (index, "ln2_normalized") in capture:
            out.captured[index, "ln2_normalized"] = h
        acts = act(h @ block.mlp.W_in + block.mlp.b_in)
        if mlp_post is not None:
            acts = mlp_post(index, acts)
        if (index, "mlp_post") in capture:
            out.captured[index, "mlp_post"] = acts
        written = acts @ block.mlp.W_out + block.mlp.b_out
        if mlp_out is not None:
            written = mlp_out(index, h, written)
        if (index, "mlp_out") in capture:
            out.captured[index, "mlp_out"] = written
        if done():
            break
        x = x + written
    if logits:
        out.logits = layer_norm(model.ln_final, x, eps) @ model.W_U + model.b_U
    return out


def hooked_forward(model, tokens: torch.Tensor, *, capture=frozenset(),
                   mlp_post: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
                   mlp_out: Callable[[int, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
                   logits: bool = True) -> Forward:
    """The same call through the model's own forward pass and its hooks.

    For models the fused pass does not cover (gated MLPs, RMS normalisation, rotary
    positions). Slower, and only ``mlp_post`` can be captured: on a gated MLP that is the
    gate's activation times the linear branch, the value the output projection multiplies.
    """
    unknown = {point for _, point in capture} - {"mlp_post", "ln2_normalized", "mlp_out"}
    if unknown:
        raise ValueError(f"the hooked pass can capture mlp_post, ln2_normalized and mlp_out only, not {sorted(unknown)}")
    if mlp_out is not None and any(point == "mlp_out" for _, point in capture):
        raise ValueError("the hooked pass captures mlp_out only when it is not replaced")
    out = Forward(logits=None)

    def at(layer: int):
        def hook(acts, hook):
            # a model held in half precision (LSAE_MODEL_DTYPE): everything of ours works in single precision, and
            # the value goes back in the model's own type. Both casts do nothing for a single-precision model.
            dtype = acts.dtype
            acts = acts.float()
            if mlp_post is not None:
                acts = mlp_post(layer, acts)
            if (layer, "mlp_post") in capture:
                out.captured[layer, "mlp_post"] = acts
            return acts.to(dtype)
        return hook

    stop = None if logits else max(layer for layer, _ in capture) + 1
    blocks = model.cfg.n_layers if stop is None else stop
    hooks = [(f"blocks.{layer}.mlp.hook_post", at(layer)) for layer in range(blocks)]

    def keep(layer: int, point: str):
        def hook(value, hook):
            out.captured[layer, point] = value.float()
            return value
        return hook

    hooks += [(f"blocks.{layer}.{HOOKS[point]}", keep(layer, point)) for layer, point in capture
              if point in ("ln2_normalized", "mlp_out")]
    if mlp_out is not None:
        inputs = {}

        def keep_input(layer: int):
            def hook(value, hook):
                inputs[layer] = value.float()
                return value
            return hook

        def change_output(layer: int):
            def hook(value, hook):
                return mlp_out(layer, inputs[layer], value.float()).to(value.dtype)
            return hook

        hooks += [(f"blocks.{layer}.ln2.hook_normalized", keep_input(layer)) for layer in range(blocks)]
        hooks += [(f"blocks.{layer}.hook_mlp_out", change_output(layer)) for layer in range(blocks)]
    result = model.run_with_hooks(tokens, fwd_hooks=hooks, stop_at_layer=stop)
    out.blocks_run = blocks
    if logits:
        out.logits = result.float()
    return out


def forward(model, tokens: torch.Tensor, **kwargs) -> Forward:
    """The fused pass where it covers the model, the model's own pass with hooks otherwise."""
    return fused_forward(model, tokens, **kwargs) if covers(model) else hooked_forward(model, tokens, **kwargs)
