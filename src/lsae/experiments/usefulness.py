"""Stage A of the plan of 23 Nov (Part 2): three reads on masks that exist. Nothing here trains anything.

- ``swap_sets`` (A1): at a matched count, every kept (token, neuron) pair is kept by both the mask and per-layer
  top-k, by the mask only, or by top-k only. Sizes by layer, how large the activations are in each group, and the KL
  with only the shared group active against the mask's and top-k's.
- ``correction_apart`` (A2): for a mask with the trained correction (y R + x S + b), the share of each layer's
  corrected output that comes by the bypass x S, the KL with the bypass switched off, and how far R turns each
  neuron's output direction.
- ``role_transfer`` (A3): for sampled neurons, switching the neuron off at the tokens where the masked model has it
  active, once in the original model and once in the masked one; the two changes in the logits are compared by
  direction (cosine) and by size (rank agreement over neurons).
"""

from __future__ import annotations

import numpy as np
import torch

from lsae.data.fused import forward
from lsae.experiments.drift import _batches, _device, _spearman


def _kl(clean_logits: torch.Tensor, logits: torch.Tensor, first: int) -> torch.Tensor:
    clean = clean_logits.log_softmax(-1)
    return (clean.exp() * (clean - logits.log_softmax(-1))).sum(-1)[:, first:]


def _topk_keep(mask, layer: int, acts: torch.Tensor, k: int) -> torch.Tensor:
    chosen = (acts - mask.baseline[layer]).abs().topk(k, dim=-1).indices
    return torch.zeros_like(acts, dtype=torch.bool).scatter_(-1, chosen, True)


@torch.no_grad()
def swap_sets(model, mask, topk: list[int], rows, batch_contexts: int, first: int) -> dict:
    """``mask`` at its current gate against per-layer top-k with ``topk[layer]`` neurons. The groups are read in
    the mask's own forward pass (top-k applied to the same activations). KL: the model with only the shared pairs
    kept; the mask; top-k (each in its own forward pass, dropped neurons at their off value)."""
    n_layers = mask.n_layers
    sizes = {name: torch.zeros(n_layers, dtype=torch.float64) for name in ("shared", "mask_only", "topk_only", "mask_kept")}
    magnitude = {name: [0.0, 0.0] for name in ("shared", "mask_only", "topk_only")}
    one_sided = torch.zeros(n_layers, mask.n_neurons, dtype=torch.float64, device=_device(mask))
    kl = {"shared_only": 0.0, "mask": 0.0, "topk": 0.0}
    tokens_seen = 0

    def reading(layer: int, acts: torch.Tensor) -> torch.Tensor:
        out, _, keep = mask._mask_layer(layer, acts, None, training=False)
        top = _topk_keep(mask, layer, acts, topk[layer])
        size = (acts - mask.baseline[layer]).abs() / mask._scale(layer)
        groups = {"shared": keep & top, "mask_only": keep & ~top, "topk_only": top & ~keep}
        for name, group in groups.items():
            g = group[:, first:]
            sizes[name][layer] += float(g.sum())
            magnitude[name][0] += float(size[:, first:][g].sum())
            magnitude[name][1] += float(g.sum())
        sizes["mask_kept"][layer] += float(keep[:, first:].sum())
        one_sided[layer] += groups["mask_only"][:, first:].flatten(0, 1).double().sum(0)
        return out

    def shared(layer: int, acts: torch.Tensor) -> torch.Tensor:
        keep = mask._mask_layer(layer, acts, None, training=False)[2] & _topk_keep(mask, layer, acts, topk[layer])
        return mask.baseline[layer] + (acts - mask.baseline[layer]) * keep

    def top_only(layer: int, acts: torch.Tensor) -> torch.Tensor:
        return mask.baseline[layer] + (acts - mask.baseline[layer]) * _topk_keep(mask, layer, acts, topk[layer])

    for batch in _batches(rows, batch_contexts, _device(mask)):
        clean = forward(model, batch).logits
        for name, rule in (("mask", reading), ("shared_only", shared), ("topk", top_only)):
            kl[name] += float(_kl(clean, forward(model, batch, mlp_post=rule).logits, first).sum())
        tokens_seen += batch.shape[0] * (batch.shape[1] - first)
    per_neuron = one_sided.flatten().sort(descending=True).values
    top_1pct = max(1, per_neuron.numel() // 100)
    return {"tokens": tokens_seen,
            "layers": [{"layer": layer, **{name: float(sizes[name][layer] / tokens_seen) for name in sizes}} for layer in range(n_layers)],
            "magnitude": {name: (total / count if count else float("nan")) for name, (total, count) in magnitude.items()},
            "kl": {name: value / tokens_seen for name, value in kl.items()},
            "mask_only_top_1pct_neurons_share": float(per_neuron[:top_1pct].sum() / per_neuron.sum()) if float(per_neuron.sum()) > 0 else 0.0}


@torch.no_grad()
def correction_apart(model, mask, rows, batch_contexts: int, first: int) -> dict:
    """For a mask with a correction. ``bypass_share``: per layer, the mean over tokens of |x S| over
    |y R| + |x S| (norms in the residual stream). ``kl`` and ``kl_bypass_off``: with the correction as trained, and
    with the bypass term left out at test time. ``direction_cosine``: per layer, the median over neurons of the cosine
    between a neuron's output direction and that direction after R."""
    n_layers = mask.n_layers
    has_bypass = hasattr(mask, "correction_weight")
    share = torch.zeros(n_layers, dtype=torch.float64)
    kl = {"kl": 0.0, "kl_bypass_off": 0.0}
    tokens_seen = 0
    state = {"bypass": True}

    def correct(layer: int, mlp_in: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
        remixed = written @ mask.correction_recon[layer] if hasattr(mask, "correction_recon") else written
        bypass = mlp_in @ mask.correction_weight[layer] if has_bypass else torch.zeros_like(remixed)
        if state["bypass"]:
            a, b = bypass[:, first:].norm(dim=-1), remixed[:, first:].norm(dim=-1)
            share[layer] += float((a / (a + b).clamp_min(1e-12)).sum())
        return remixed + (bypass if state["bypass"] else 0) + mask.correction_bias[layer]

    def masked(layer: int, acts: torch.Tensor) -> torch.Tensor:
        return mask._mask_layer(layer, acts, None, training=False)[0]

    for batch in _batches(rows, batch_contexts, _device(mask)):
        clean = forward(model, batch).logits
        for name, on in (("kl", True), ("kl_bypass_off", False)):
            state["bypass"] = on
            kl[name] += float(_kl(clean, forward(model, batch, mlp_post=masked, mlp_out=correct).logits, first).sum())
        tokens_seen += batch.shape[0] * (batch.shape[1] - first)
    cosines = []
    for layer in range(n_layers):
        w = model.blocks[layer].mlp.W_out.detach()
        turned = w @ mask.correction_recon[layer] if hasattr(mask, "correction_recon") else w
        cosines.append(float(torch.nn.functional.cosine_similarity(w, turned, dim=-1).median()))
    return {"tokens": tokens_seen, "bypass_share": (share / tokens_seen).tolist(), "direction_cosine": cosines,
            **{name: value / tokens_seen for name, value in kl.items()}}


@torch.no_grad()
def role_transfer(model, mask, rows, batch_contexts: int, first: int, n_neurons: int, seed: int = 0) -> dict:
    """``n_neurons`` drawn uniformly over layers and indices. For each, at the (context, position) pairs where the
    masked model keeps it, the neuron is set to its off value: in the original model (nothing else changed), and in
    the masked model (with its correction, if it has one). ``direction_agreement``: the mean over neurons of the
    cosine between the two changes in the logits, taken over the scored positions of each batch and averaged over
    batches. ``size_rank_agreement``: Spearman, over neurons, of the two changes' norms. A neuron never kept on
    ``rows`` is left out."""
    generator = np.random.default_rng(seed)
    picks = [(int(generator.integers(mask.n_layers)), int(generator.integers(mask.n_neurons))) for _ in range(n_neurons)]
    correct = mask._correct if mask.cfg.correction is not None else None
    cosine = {p: [] for p in picks}
    size = {p: [[], []] for p in picks}

    for batch in _batches(rows, batch_contexts, _device(mask)):
        original = forward(model, batch).logits
        logits, _, kept = mask.masked(batch)

        def off_in_original(target_layer, neuron, where):
            def rule(layer: int, acts: torch.Tensor) -> torch.Tensor:
                if layer != target_layer:
                    return acts
                acts = acts.clone()
                acts[..., neuron] = torch.where(where, mask.baseline[layer, neuron], acts[..., neuron])
                return acts
            return rule

        def off_in_masked(target_layer, neuron, where):
            def rule(layer: int, acts: torch.Tensor) -> torch.Tensor:
                out = mask._mask_layer(layer, acts, None, training=False)[0]
                if layer == target_layer:
                    out = out.clone()
                    out[..., neuron] = torch.where(where, mask.baseline[layer, neuron], out[..., neuron])
                return out
            return rule

        for layer, neuron in picks:
            where = kept[:, :, layer, neuron]
            if not bool(where[:, first:].any()):
                continue
            d_original = (forward(model, batch, mlp_post=off_in_original(layer, neuron, where)).logits - original)[:, first:]
            d_masked = (forward(model, batch, mlp_post=off_in_masked(layer, neuron, where), mlp_out=correct).logits - logits)[:, first:]
            na, nb = float(d_original.norm()), float(d_masked.norm())   # no flattened double copies: the logits are large
            if na == 0 or nb == 0:
                continue
            cosine[(layer, neuron)].append(float((d_original * d_masked).sum()) / (na * nb))
            size[(layer, neuron)][0].append(na)
            size[(layer, neuron)][1].append(nb)
            del d_original, d_masked
    scored = [p for p in picks if cosine[p]]
    per_neuron = np.array([np.mean(cosine[p]) for p in scored])
    sizes = np.array([[np.mean(size[p][0]), np.mean(size[p][1])] for p in scored])
    return {"neurons": len(scored), "asked": n_neurons,
            "direction_agreement": float(per_neuron.mean()) if len(scored) else float("nan"),
            "direction_agreement_median": float(np.median(per_neuron)) if len(scored) else float("nan"),
            "size_rank_agreement": _spearman(sizes[:, 0], sizes[:, 1]) if len(scored) >= 3 else float("nan"),
            "size_ratio_median": float(np.median(sizes[:, 1] / sizes[:, 0])) if len(scored) else float("nan"),
            "contexts": int(len(rows)),
            # in the order drawn, so a read on the first n neurons can be taken from a read on more
            "per_neuron": [[layer, neuron, float(np.mean(cosine[(layer, neuron)])) if cosine[(layer, neuron)] else None]
                           for layer, neuron in picks]}


@torch.no_grad()
def correction_replaced(model, mask, fit_rows, rows, batch_contexts: int, first: int, ranks=(1, 8, 64)) -> dict:
    """For a mask with a re-mixing matrix R (a layer's output is y R + x S + b). KL on ``rows`` with R, in every layer
    at once: as trained; the identity (b and S kept); one scalar a layer (b and S kept), the least-squares scalar
    sum <y, yR> / sum <y, y> measured in the as-trained model on ``fit_rows``; the trace of R over its width as the
    scalar; the identity plus the ``ranks`` largest directions of R - I; and with no correction at all (R = I, b = 0,
    S = 0)."""
    n = mask.n_layers
    recon = mask.correction_recon
    has_bypass = hasattr(mask, "correction_weight")
    num, den = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
    trace = [float(recon[layer].diagonal().mean()) for layer in range(n)]
    state = {"mode": "fit", "scalar": [1.0] * n}
    # the identity plus the best rank-r approximation of R - I, per layer (plan of 25 Nov, item 3, step 1)
    eye = torch.eye(recon.shape[-1], device=recon.device, dtype=recon.dtype)
    u, sv, vh = torch.linalg.svd((recon - eye).float())
    low = {r: eye + ((u[:, :, :r] * sv[:, None, :r]) @ vh[:, :r]).to(recon.dtype) for r in ranks}

    def masked(layer: int, acts: torch.Tensor) -> torch.Tensor:
        return mask._mask_layer(layer, acts, None, training=False)[0]

    def correct(layer: int, mlp_in: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
        mode = state["mode"]
        if mode == "nothing":
            return written
        if mode in ("fit", "trained"):
            remixed = written @ recon[layer]
            if mode == "fit":
                y = written[:, first:].double()
                num[layer] += float((y * remixed[:, first:].double()).sum())
                den[layer] += float((y * y).sum())
        elif mode == "identity":
            remixed = written
        elif mode.startswith("rank"):
            remixed = written @ low[int(mode[4:])][layer]
        else:
            remixed = written * (state["scalar"][layer] if mode == "scalar" else trace[layer])
        if has_bypass:
            remixed = remixed + mlp_in @ mask.correction_weight[layer]
        return remixed + mask.correction_bias[layer]

    for batch in _batches(fit_rows, batch_contexts, _device(mask)):
        forward(model, batch, mlp_post=masked, mlp_out=correct)
    state["scalar"] = (num / den.clamp_min(1e-30)).tolist()
    modes = ("trained", "identity", "scalar", "trace", "nothing") + tuple(f"rank{r}" for r in ranks)
    kl = dict.fromkeys(modes, 0.0)
    tokens_seen = 0
    for batch in _batches(rows, batch_contexts, _device(mask)):
        clean = forward(model, batch).logits
        for mode in modes:
            state["mode"] = mode
            kl[mode] += float(_kl(clean, forward(model, batch, mlp_post=masked, mlp_out=correct).logits, first).sum())
        tokens_seen += batch.shape[0] * (batch.shape[1] - first)
    return {"tokens": tokens_seen, "scalar": state["scalar"], "trace_scalar": trace, "has_bypass": has_bypass,
            **{f"kl_{mode}": value / tokens_seen for mode, value in kl.items()}}
