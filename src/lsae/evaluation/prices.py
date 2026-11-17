"""The price read on neurons (plan of 2026-11-17, gate 2; the rule set by the lead author on 17 Nov).

The optimality condition of a budget equalises the price of the marginal token, the one at a neuron's gate. So the
read that decides is ``marginal``: for each neuron, the mean over its band tokens (scored tokens where its magnitude
is within ``band_width``, relative, of its gate) of ``-dKL/dv * (a - b)``. ``v`` is the neuron's value in the masked
pass (``a`` where kept, ``b`` where dropped), ``a`` its activation there, ``b`` its off value, and KL the context's
summed divergence of the masked model from the unmodified one; the derivative is the total one, through every later
layer. It is the first-order KL saved per token by keeping the neuron there. A neuron is read with
``min_band_tokens`` or more band tokens.

Reported beside it, with no rule: ``h``, SAE stage 1's estimator carried over, the mean over the tokens where the
neuron is kept of ``0.5 * (dCE/dv * (a - b))^2`` with CE the masked model's summed next-token loss.

``exact_toggle`` checks ``marginal`` by flipping one neuron's decision on its band tokens (kept to dropped, and
dropped to kept, in two passes) and measuring the KL saved by keeping, per band token.

The gate: a threshold mask's threshold (times its common scale) in units of the neuron's scale, or under per-layer
top-k the layer's k-th largest magnitude at that token.
"""

import math

import numpy as np
import torch

from lsae.data.fused import forward


def band(mask, layer: int, deviation: torch.Tensor, band_width: float) -> torch.Tensor:
    """Which (token, neuron) pairs of a layer have a magnitude within ``band_width`` (relative) of their gate."""
    kind = mask.cfg.mask.kind
    if kind == "threshold":
        magnitude = deviation.abs() / mask._scale(layer)
        theta = mask.threshold[layer] * mask.gate_scale
        return (magnitude - theta).abs() <= band_width * theta
    if kind == "topk_layer" and mask.cfg.mask.score == "magnitude":
        magnitude = deviation.abs()
        kth = magnitude.topk(mask.cfg.mask.k[layer], dim=-1).values[..., -1:]
        return (magnitude - kth).abs() <= band_width * kth
    raise ValueError(f"no gate to read prices at for a {kind} mask")


def price_terms(model, mask, tokens: torch.Tensor, first: int) -> list[dict]:
    """Per layer, on one batch: the deviation ``a - b``, the keep decisions, and the total derivatives of the summed KL
    and of the masked model's summed next-token loss with respect to the neurons' values, [contexts, positions, neurons]."""
    store = []
    with torch.no_grad():
        clean = forward(model, tokens).logits.log_softmax(-1)
    with torch.enable_grad():
        def fn(layer: int, acts: torch.Tensor) -> torch.Tensor:
            out, _, keep = mask._mask_layer(layer, acts, None, training=False)
            shift = torch.zeros_like(out, requires_grad=True)   # dKL/dshift is dKL/dv, through every later layer
            store.append({"deviation": (acts - mask.baseline[layer]).detach(), "keep": keep.detach(), "shift": shift})
            return out + shift

        logits = forward(model, tokens, mlp_post=fn).logits
        masked = logits.log_softmax(-1)
        kl = (clean.exp() * (clean - masked)).sum(-1)[:, first:].sum()
        ce = -masked[:, :-1].gather(-1, tokens[:, 1:].unsqueeze(-1)).squeeze(-1)[:, first:].sum()
        shifts = [s["shift"] for s in store]
        g_kl = torch.autograd.grad(kl, shifts, retain_graph=True)
        g_ce = torch.autograd.grad(ce, shifts)
    return [{"deviation": s["deviation"], "keep": s["keep"], "g_kl": a, "g_ce": c} for s, a, c in zip(store, g_kl, g_ce)]


def spread(values) -> dict:
    """10th, 50th and 90th percentiles, their ratio (unbounded if the 10th is not positive and the 90th is), and the
    share at or under zero."""
    values = np.asarray([v for v in values if v is not None], dtype=float)
    if values.size == 0:
        return {"p10": None, "p50": None, "p90": None, "ratio": None, "share_not_positive": None}
    p10, p50, p90 = (float(np.percentile(values, q)) for q in (10, 50, 90))
    ratio = p90 / p10 if p10 > 0 else (math.inf if p90 > 0 else math.nan)
    return {"p10": p10, "p50": p50, "p90": p90, "ratio": ratio, "share_not_positive": float((values <= 0).mean())}


def _batches(tokens: np.ndarray, batch_contexts: int, device):
    for start in range(0, tokens.shape[0] - batch_contexts + 1, batch_contexts):
        yield torch.from_numpy(np.array(tokens[start:start + batch_contexts], dtype=np.int64)).to(device)


def neuron_prices(model, mask, tokens: np.ndarray, batch_contexts: int, first: int, band_width: float = 0.1,
                  min_band_tokens: int = 200, min_tokens: int = 100) -> dict:
    device = mask.baseline.device
    layers, n = mask.n_layers, mask.n_neurons
    band_sum = torch.zeros(layers, n, dtype=torch.float64)
    band_count = torch.zeros(layers, n, dtype=torch.float64)
    h_sum = torch.zeros(layers, n, dtype=torch.float64)
    kept_count = torch.zeros(layers, n, dtype=torch.float64)
    n_tokens = 0
    for batch in _batches(tokens, batch_contexts, device):
        for layer, t in enumerate(price_terms(model, mask, batch, first)):
            dev, keep = t["deviation"][:, first:], t["keep"][:, first:]
            in_band = band(mask, layer, t["deviation"], band_width)[:, first:]
            saved = -(t["g_kl"][:, first:] * dev)
            band_sum[layer] += (saved * in_band).sum((0, 1)).double().cpu()
            band_count[layer] += in_band.sum((0, 1)).double().cpu()
            h_sum[layer] += (0.5 * (t["g_ce"][:, first:] * dev).pow(2) * keep).sum((0, 1)).double().cpu()
            kept_count[layer] += keep.sum((0, 1)).double().cpu()
        n_tokens += batch.shape[0] * (batch.shape[1] - first)
    read = band_count >= min_band_tokens
    marginal = torch.where(read, band_sum / band_count.clamp(min=1), torch.full_like(band_sum, math.nan))
    live = kept_count >= min_tokens
    h = torch.where(live, h_sum / kept_count.clamp(min=1), torch.full_like(h_sum, math.nan))
    out = {"tokens": n_tokens, "band_width": band_width, "min_band_tokens": min_band_tokens, "read": int(read.sum()),
           "marginal": [[None if math.isnan(v) else v for v in row] for row in marginal.tolist()],
           "band_tokens": band_count.long().tolist(),
           "h": [[None if math.isnan(v) else v for v in row] for row in h.tolist()],
           **spread(marginal[read].tolist()), "h_spread": spread(h[live].tolist())}
    return out


@torch.no_grad()
def exact_toggle(model, mask, tokens: np.ndarray, neurons: list[tuple[int, int]], band_width: float,
                 batch_contexts: int, first: int) -> list[dict]:
    """For each (layer, neuron): the exact KL saved by keeping it, per band token, from flipping its decision on its
    band tokens one neuron at a time (dropped where kept, and kept where dropped, in two passes)."""
    device = mask.baseline.device
    totals = {key: [0.0, 0] for key in neurons}

    def run(batch, target=None, flip=None):
        def fn(layer: int, acts: torch.Tensor) -> torch.Tensor:
            out, _, keep = mask._mask_layer(layer, acts, None, training=False)
            if target is None or layer != target[0]:
                return out
            j = target[1]
            deviation = acts - mask.baseline[layer]
            selected = band(mask, layer, deviation, band_width)[..., j]
            selected[:, :first] = False
            selected &= keep[..., j] if flip == "off" else ~keep[..., j]
            out = out.clone()
            out[..., j] = torch.where(selected, mask.baseline[layer][j] if flip == "off" else acts[..., j], out[..., j])
            run.selected = int(selected.sum())
            return out

        masked = forward(model, batch, mlp_post=fn).logits.log_softmax(-1)
        return float((clean.exp() * (clean - masked)).sum(-1)[:, first:].sum())

    for batch in _batches(tokens, batch_contexts, device):
        clean = forward(model, batch).logits.log_softmax(-1)
        base = run(batch)
        for key in neurons:
            off = run(batch, key, "off")
            n_off = run.selected
            on = run(batch, key, "on")
            n_on = run.selected
            totals[key][0] += (off - base) - (on - base)
            totals[key][1] += n_off + n_on
    return [{"layer": layer, "neuron": j, "band_tokens": count, "saved_per_token": total / count if count else None}
            for (layer, j), (total, count) in totals.items()]


def read_prices(run_dir, model, tokens: np.ndarray, toggle_tokens: np.ndarray, n_toggle: int = 200, band_width: float = 0.1,
                min_band_tokens: int = 200, min_tokens: int = 100, seed: int = 0) -> dict:
    """A finished mask run's prices on ``tokens``, and the exact toggle on ``n_toggle`` of the neurons read, an equal
    number from each fifth of ``marginal``, on ``toggle_tokens``; written to ``read-prices.json`` in the run's directory."""
    import json
    from pathlib import Path

    from lsae.evaluation.reads import rank_correlation
    from lsae.run import load_run

    run_dir = Path(run_dir)
    cfg, _, model, mask = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    out = {"run": cfg.run.name, **neuron_prices(model, mask, tokens, cfg.eval.batch_contexts, first, band_width,
                                                min_band_tokens, min_tokens)}
    read = [(value, layer, j) for layer, row in enumerate(out["marginal"]) for j, value in enumerate(row) if value is not None]
    read.sort()
    generator = np.random.default_rng(seed)
    chosen = []
    if read:
        fifths = np.array_split(np.arange(len(read)), 5)
        per = max(1, n_toggle // 5)
        for fifth in fifths:
            if len(fifth):
                chosen += [read[i] for i in generator.choice(fifth, size=min(per, len(fifth)), replace=False)]
        chosen = chosen[:n_toggle]
    exact = exact_toggle(model, mask, toggle_tokens, [(layer, j) for _, layer, j in chosen], band_width,
                         cfg.eval.batch_contexts, first)
    pairs = [(value, e["saved_per_token"]) for (value, _, _), e in zip(chosen, exact) if e["saved_per_token"] is not None]
    out.update({"toggled": len(chosen), "toggle_tokens": int(toggle_tokens.shape[0] * (toggle_tokens.shape[1] - first)),
                "exact": [{**e, "marginal": value} for (value, _, _), e in zip(chosen, exact)],
                "rank_correlation_marginal_exact": rank_correlation([a for a, _ in pairs], [b for _, b in pairs]) if len(pairs) > 1 else None,
                "exact_spread": spread([b for _, b in pairs])})
    (run_dir / "read-prices.json").write_text(json.dumps(out) + "\n")
    return out


PREDICTED_TOPK, PREDICTED_LEARNED, CHECK = 10.0, 3.0, 0.7


def prediction(topk: list[float], learned: list[float], correlation: list[float]) -> str:
    """Gate 2's prediction, fixed on 17 Nov: the 90th-over-10th spread of the marginal read is 10 or more under top-k
    and under 3 under learned thresholds, in every seed. "cut" if under 3 under top-k in every seed. The read stands
    only if marginal and exact agree in rank at 0.7 or more in every seed."""
    if not all(c is not None and c >= CHECK for c in correlation):
        return "read on the exact figures alone: the marginal read and the exact toggle disagree"
    if all(r >= PREDICTED_TOPK for r in topk) and all(r < PREDICTED_LEARNED for r in learned):
        return "holds"
    if all(r < PREDICTED_LEARNED for r in topk):
        return "cut"
    return "mixed"
