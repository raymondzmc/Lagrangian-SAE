"""Evaluation of a neuron mask against the unmodified model, on held-out text.

- KL divergence from the unmodified model's next-token distribution to the masked model's;
- next-token loss of both and the increase;
- how often the two agree on the most likely next token;
- the number of neurons kept per token, in total and by layer, its spread over tokens, and the share of neurons
  never kept on the scored tokens.

``solve_mask_scale`` finds the common scale on a threshold mask's thresholds at which it keeps a given number of
neurons per token on some rows, so that arms are compared at one count. For a band mask the same number widens or
narrows every band around its neuron's median; ``solve_layer_scales`` finds one such number a layer instead, so
that every layer keeps its own budget (published baselines, 13 Dec).

Positions before the first scored one are masked like the rest but not scored. The loss
needs a next token, so it leaves out each context's last position; the other measures
include it.
"""

import numpy as np
import torch

from lsae.data.fused import forward


@torch.no_grad()
def evaluate_mask(model, mask, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool,
                  device: str) -> dict:
    first = 1 if drop_first_position else 0
    n_layers = mask.n_layers
    kl = agree = 0.0
    ce = {"clean": 0.0, "masked": 0.0}
    per_layer = torch.zeros(n_layers, dtype=torch.float64)
    n_tokens = n_loss = 0
    total_sq = 0.0
    ever = torch.zeros(n_layers, mask.n_neurons, dtype=torch.bool)

    for index in range(tokens.shape[0] // batch_contexts):
        rows = tokens[index * batch_contexts:(index + 1) * batch_contexts]
        batch = torch.from_numpy(np.array(rows, dtype=np.int64)).to(device)
        clean = forward(model, batch).logits.log_softmax(-1)   # the frozen model: the teacher of a run that trains weights
        logits, counts, kept = mask.masked(batch)
        ever |= kept[:, first:].flatten(0, 1).any(0).cpu()
        total_sq += counts[:, first:].sum(-1).double().pow(2).sum().item()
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
        "active_sd_over_tokens": max(0.0, total_sq / n_tokens - active**2) ** 0.5,
        "never_active_frac": float((~ever).double().mean()),
    }


@torch.no_grad()
def _count(model, mask, tokens: np.ndarray, batch_contexts: int, first: int) -> float:
    device = next(iter(mask.buffers())).device
    total, n = 0.0, 0
    for start in range(0, tokens.shape[0] - batch_contexts + 1, batch_contexts):
        batch = torch.from_numpy(np.array(tokens[start:start + batch_contexts], dtype=np.int64)).to(device)
        _, counts = mask.masked_logits(batch)
        total += counts[:, first:].sum().item()
        n += batch.shape[0] * (batch.shape[1] - first)
    return total / n


def solve_mask_scale(model, mask, tokens: np.ndarray, batch_contexts: int, first: int, target: float,
                     tolerance: float = 0.001, max_steps: int = 60) -> dict:
    """The common scale on a threshold mask's thresholds at which it keeps ``target`` neurons per token on
    ``tokens``: bisection on the log of the scale, stopped inside ``tolerance`` (relative) or after ``max_steps``.
    The mask's scale is put back as it was. A top-k mask keeps what it keeps: scale 1 and its measured count. A band
    mask's scale multiplies every band's width around its neuron's median."""
    if mask.cfg.mask.kind not in ("threshold", "band"):
        return {"gate_scale": 1.0, "active": _count(model, mask, tokens, batch_contexts, first)}
    before = mask.gate_scale

    def active(scale: float) -> float:
        mask.gate_scale = scale
        return _count(model, mask, tokens, batch_contexts, first)

    try:
        low, high = 1.0, 1.0   # the count is above the target at ``low`` and at or under it at ``high``
        for _ in range(40):
            if active(low) > target:
                break
            low /= 2
        for _ in range(40):
            if active(high) <= target:
                break
            high *= 2
        scale, count = high, active(high)
        for _ in range(max_steps):
            if abs(count - target) <= tolerance * target:
                break
            scale = (low * high) ** 0.5
            count = active(scale)
            if count > target:
                low = scale
            else:
                high = scale
        return {"gate_scale": scale, "active": count}
    finally:
        mask.gate_scale = before


@torch.no_grad()
def solve_layer_scales(model, mask, tokens: np.ndarray, batch_contexts: int, first: int, target: float,
                       tolerance: float = 0.001, max_steps: int = 60) -> dict:
    """One scale a layer on a band mask's widths, at which every layer keeps ``target`` neurons per token on
    ``tokens`` with all layers masked at once (and the trained correction applied, if there is one). Layers are
    solved in order, because a layer's count depends on the masks before it and on nothing after it: a layer's
    activations are read once with the earlier layers at their solved scales and held on the device while its own
    scale is bisected. The mask's scales are put back as they were."""
    if mask.cfg.mask.kind != "band":
        raise ValueError("one scale a layer is solved for a band mask")
    device = next(iter(mask.buffers())).device
    before = mask.layer_scale
    scales = torch.ones(mask.n_layers, dtype=torch.float64)
    mask.layer_scale = scales
    counts = []
    try:
        for layer in range(mask.n_layers):

            def earlier(index: int, acts: torch.Tensor, layer=layer) -> torch.Tensor:
                return acts if index >= layer else mask._mask_layer(index, acts, None, training=False)[0]

            def corrected(index: int, mlp_in: torch.Tensor, written: torch.Tensor, layer=layer) -> torch.Tensor:
                return written if index >= layer else mask._correct(index, mlp_in, written)

            held = torch.cat([forward(mask.masked_model, batch, capture={(layer, "mlp_post")}, mlp_post=earlier,
                                      mlp_out=corrected if mask.cfg.correction is not None else None, logits=False)
                              .captured[layer, "mlp_post"][:, first:].flatten(0, 1)
                              for batch in _batches(tokens, batch_contexts, device)])

            def active(scale: float, layer=layer, held=held) -> float:
                scales[layer] = scale
                return mask._mask_layer(layer, held, None, training=False)[1].double().mean().item()

            low, high = 1.0, 1.0   # the count is above the target at ``low`` and at or under it at ``high``
            for _ in range(40):
                if active(low) > target:
                    break
                low /= 2
            for _ in range(40):
                if active(high) <= target:
                    break
                high *= 2
            scale, count = high, active(high)
            for _ in range(max_steps):
                if abs(count - target) <= tolerance * target:
                    break
                scale = (low * high) ** 0.5
                count = active(scale)
                if count > target:
                    low = scale
                else:
                    high = scale
            scales[layer] = scale
            counts.append(count)
            del held
        return {"layer_scales": scales.tolist(), "active_per_layer": counts, "active": sum(counts)}
    finally:
        mask.layer_scale = before


def _batches(tokens: np.ndarray, batch_contexts: int, device):
    for start in range(0, tokens.shape[0] - batch_contexts + 1, batch_contexts):
        yield torch.from_numpy(np.array(tokens[start:start + batch_contexts], dtype=np.int64)).to(device)


@torch.no_grad()
def evaluate_layer(model, mask, layer: int, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool,
                   device: str) -> dict:
    """One layer of a mask scored with that layer alone replaced, by the definitions ``evaluation.metrics.evaluate``
    uses for a transcoder at the same site, so that the two can be put side by side:

    - FVU: squared error of what the sparse layer writes against the unmodified MLP output, over the squared
      deviation of that output from its mean over the whole evaluation set; the inputs are the unmodified model's;
    - KL from the unmodified model's next-token distribution to the model's with this layer's output replaced at
      every scored position (positions before the first scored one keep the model's own output), and the loss of
      both;
    - the number of neurons kept per token.
    """
    first = 1 if drop_first_position else 0
    sse = sum_sq = active = kl = 0.0
    sum_y = None
    ce = {"clean": 0.0, "spliced": 0.0}
    n_tokens = n_loss = 0
    for batch in _batches(tokens, batch_contexts, device):
        captured = mask.capture_layers(batch, [layer])
        y = captured[layer, "mlp_out"][:, first:]
        y_hat, count = mask.reconstruct_layer(layer, captured, training=False)
        y_hat = y_hat[:, first:]
        sse += (y - y_hat).pow(2).sum().item()
        sum_sq += y.pow(2).sum().item()
        batch_sum = y.sum((0, 1)).cpu().double()
        sum_y = batch_sum if sum_y is None else sum_y + batch_sum
        active += count[:, first:].sum().item()
        n_tokens += y.shape[0] * y.shape[1]

        def splice(index: int, mlp_in: torch.Tensor, written: torch.Tensor, y_hat=y_hat) -> torch.Tensor:
            return written if index != layer else torch.cat([written[:, :first], y_hat.to(written.dtype)], dim=1)

        clean = forward(model, batch).logits.log_softmax(-1)
        spliced = forward(model, batch, mlp_out=splice).logits.log_softmax(-1)
        kl += (clean.exp() * (clean - spliced)).sum(-1)[:, first:].sum().item()
        target = batch[:, 1:].unsqueeze(-1)  # position t predicts token t + 1
        for name, log_probs in (("clean", clean), ("spliced", spliced)):
            ce[name] += -log_probs[:, :-1].gather(-1, target).squeeze(-1)[:, first:].sum().item()
        n_loss += batch.shape[0] * (batch.shape[1] - 1 - first)
        del clean, spliced
    total_variance = sum_sq - n_tokens * (sum_y / n_tokens).pow(2).sum().item()
    return {
        "layer": layer,
        "tokens": n_tokens,
        "active": active / n_tokens,
        "fvu": sse / total_variance,
        "mse": sse / (n_tokens * y.shape[-1]),
        "kl": kl / n_tokens,
        "ce_clean": ce["clean"] / n_loss,
        "ce_spliced": ce["spliced"] / n_loss,
        "ce_delta": (ce["spliced"] - ce["clean"]) / n_loss,
    }


@torch.no_grad()
def solve_layer_scale(model, mask, layer: int, tokens: np.ndarray, batch_contexts: int, first: int, target: float,
                      tolerance: float = 0.001, max_steps: int = 60) -> dict:
    """``solve_mask_scale`` for one layer by itself: the scale on the thresholds at which the layer keeps
    ``target`` neurons per token on the unmodified model's activations on ``tokens``. The layer's activations on
    those rows are held on the device while the scale is solved."""
    device = next(iter(mask.buffers())).device
    held = [{(layer, "mlp_post"): mask.capture_layers(batch, [layer])[layer, "mlp_post"]}
            for batch in _batches(tokens, batch_contexts, device)]
    n = sum(c[layer, "mlp_post"].shape[0] * (c[layer, "mlp_post"].shape[1] - first) for c in held)
    before = mask.gate_scale

    def active(scale: float) -> float:
        mask.gate_scale = scale
        return sum(mask._mask_layer(layer, c[layer, "mlp_post"], None, training=False)[1][:, first:].sum().item() for c in held) / n

    try:
        if mask.cfg.mask.kind != "threshold":
            return {"gate_scale": 1.0, "active": active(1.0)}
        low, high = 1.0, 1.0   # the count is above the target at ``low`` and at or under it at ``high``
        for _ in range(40):
            if active(low) > target:
                break
            low /= 2
        for _ in range(40):
            if active(high) <= target:
                break
            high *= 2
        scale, count = high, active(high)
        for _ in range(max_steps):
            if abs(count - target) <= tolerance * target:
                break
            scale = (low * high) ** 0.5
            count = active(scale)
            if count > target:
                low = scale
            else:
                high = scale
        return {"gate_scale": scale, "active": count}
    finally:
        mask.gate_scale = before


def evaluate_layers(model, mask, tokens: np.ndarray, batch_contexts: int, drop_first_position: bool, device: str,
                    solve_on: np.ndarray | None = None, tolerance: float = 0.001) -> dict:
    """Every layer of a layerwise run scored by itself (``evaluate_layer``). With ``solve_on``, each layer's
    thresholds are first scaled so that it keeps its own budget on those rows, and the scale is recorded."""
    first = 1 if drop_first_position else 0
    out = {}
    for layer in mask.layers:
        scale = None
        if solve_on is not None:
            scale = solve_layer_scale(model, mask, layer, solve_on, batch_contexts, first, mask.layer_budget(layer), tolerance)
        before = mask.gate_scale
        mask.gate_scale = before if scale is None else scale["gate_scale"]
        try:
            scored = evaluate_layer(model, mask, layer, tokens, batch_contexts, drop_first_position, device)
        finally:
            mask.gate_scale = before
        if scale is not None:
            scored.update({"gate_scale": scale["gate_scale"], "budget": mask.layer_budget(layer), "solved_active": scale["active"]})
        out[str(layer)] = scored
    return {"layers": out}


def mask_budget(cfg) -> float:
    """The number of kept neurons per token a mask run is scored at: its objective's target, else what it keeps."""
    terms = [t for t in cfg.objective.terms if t.count == "active"]
    if terms:
        return float(terms[0].target)
    mask = cfg.trainable.mask
    if mask.kind in ("threshold", "band"):
        return float(mask.initial_active)
    if mask.kind == "hard_concrete":
        return float(round(mask.initial_active))
    return float(sum(mask.k)) if mask.kind in ("topk_layer", "topk_scaled") else float(mask.k)


def score_matched(run_dir, model, solve_contexts: int, contexts: int, split: str = "val") -> dict:
    """A finished mask run scored at its budget: the common scale solved on the first ``solve_contexts`` rows of
    ``split``, then the first ``contexts`` rows of the evaluation split scored. Written to its ``final.json`` as
    ``eval_matched``; what the run recorded itself is left as it was."""
    import json
    from pathlib import Path

    from lsae.run import load_run

    run_dir = Path(run_dir)
    cfg, store, model, mask = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    target = mask_budget(cfg)
    solved = solve_mask_scale(model, mask, store.rows(getattr(cfg.data, split))[:solve_contexts], cfg.eval.batch_contexts,
                              first, target)
    mask.gate_scale = solved["gate_scale"]
    try:
        scored = evaluate_mask(model, mask, store.rows(getattr(cfg.data, cfg.eval.split))[:contexts], cfg.eval.batch_contexts,
                               cfg.data.drop_first_position, cfg.run.device)
    finally:
        mask.gate_scale = 1.0
    out = {**scored, "gate_scale": solved["gate_scale"],
           "solved_on": {"split": split, "contexts": solve_contexts, "active": solved["active"], "target": target}}
    path = run_dir / "final.json"
    final = json.loads(path.read_text())
    final["eval_matched"] = out
    path.write_text(json.dumps(final, indent=2) + "\n")
    return out
