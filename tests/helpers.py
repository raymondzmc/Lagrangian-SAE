"""Small stand-ins shared by tests: a random two-layer transformer and a token array."""

import numpy as np
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

D_MODEL, N_CTX, D_VOCAB = 16, 12, 50


def tiny_model(seed: int = 0, normalization: str = "LN", act_fn: str = "gelu") -> HookedTransformer:
    cfg = HookedTransformerConfig(
        n_layers=2, d_model=D_MODEL, n_ctx=N_CTX, d_head=4, n_heads=4, d_vocab=D_VOCAB,
        d_mlp=32, act_fn=act_fn, normalization_type=normalization, seed=seed, device="cpu",
    )
    model = HookedTransformer(cfg)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def tiny_tokens(n_contexts: int = 88, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, D_VOCAB, size=(n_contexts, N_CTX), dtype=np.int32)


def unsettled(model):
    """Move every parameter off its initial value, so a forgotten bias or scale shows."""
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    return model


def tiny_gated_model(seed: int = 0) -> HookedTransformer:
    """Two layers of the kind recent models use: gated MLPs, RMS normalisation, rotary positions."""
    cfg = HookedTransformerConfig(
        n_layers=2, d_model=D_MODEL, n_ctx=N_CTX, d_head=4, n_heads=4, d_vocab=D_VOCAB,
        d_mlp=32, act_fn="silu", gated_mlp=True, normalization_type="RMS",
        positional_embedding_type="rotary", seed=seed, device="cpu",
    )
    model = HookedTransformer(cfg)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
