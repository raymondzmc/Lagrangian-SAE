"""The drift diagnosis (plans/archive/2026-11-20-debug-high-percentage-activations): measurements on a threshold mask's
snapshots. Every function takes the model, the mask (loaded with the snapshot's state) and token rows; nothing here
trains anything.

- ``matched``: KL at the count K, the common scale on the thresholds solved on one set of rows, scored on another.
- ``units``: per layer, the thresholds against the kernel width and the step size, and the share of a neuron's
  tokens that fall inside the kernel's band around its threshold (all in units of the neuron's mean magnitude).
- ``direction``: for sampled neurons, the threshold's real effect on KL (moved up and down by ``delta``) against
  the derivative training uses.
- ``consistency``: per neuron, the mean of the per-batch training gradient over its spread, for KL alone and for
  the whole loss (KL plus the multiplier's hinge on the count).
- ``layer_damage``: the KL recovered at a matched count when one layer's thresholds are put back to the start's.
- ``budgets_or_choice``: (a) the start's thresholds at the drifted per-layer counts; (b) the drifted thresholds at
  the start's per-layer counts.
- ``starvation``: neurons kept per token, and how KL depends on it.
"""

from __future__ import annotations

import numpy as np
import torch

from lsae.data.fused import forward
from lsae.evaluation.mask import evaluate_mask, solve_mask_scale


def _device(mask) -> torch.device:
    return next(iter(mask.buffers())).device


def _batches(rows: np.ndarray, batch_contexts: int, device) -> list[torch.Tensor]:
    return [torch.from_numpy(np.array(rows[i:i + batch_contexts], dtype=np.int64)).to(device)
            for i in range(0, rows.shape[0] - batch_contexts + 1, batch_contexts)]


@torch.no_grad()
def _kl_and_counts(model, mask, batches: list[torch.Tensor], first: int):
    """Per-token KL [tokens] and per-token per-layer counts [tokens, layers] at the mask's inference gate."""
    kls, counts = [], []
    for batch in batches:
        clean = forward(model, batch).logits.log_softmax(-1)
        logits, count = mask.masked_logits(batch)
        masked = logits.log_softmax(-1)
        kls.append((clean.exp() * (clean - masked)).sum(-1)[:, first:].flatten())
        counts.append(count[:, first:].flatten(0, 1))
    return torch.cat(kls), torch.cat(counts)


def _kl(model, mask, batches, first) -> float:
    return float(_kl_and_counts(model, mask, batches, first)[0].mean())


def matched(model, mask, solve_rows, score_rows, batch_contexts: int, first: int, target: float,
            tolerance: float = 0.001) -> dict:
    """KL and count at K: the common scale solved on ``solve_rows`` (to ``tolerance``, relative), then ``score_rows`` scored."""
    solved = solve_mask_scale(model, mask, solve_rows, batch_contexts, first, target, tolerance=tolerance)
    mask.gate_scale = solved["gate_scale"]
    try:
        scored = evaluate_mask(model, mask, score_rows, batch_contexts, bool(first), str(_device(mask)))
    finally:
        mask.gate_scale = 1.0
    return {"kl": scored["kl"], "active": scored["active"], "gate_scale": solved["gate_scale"],
            "active_per_layer": scored["active_per_layer"]}


# ---------------------------------------------------------------------------------------------- units


@torch.no_grad()
def units(model, mask, rows, batch_contexts: int, first: int, lr: float) -> list[dict]:
    """Per layer: the thresholds' quartiles, the kernel width and the peak step over the median threshold, the
    share of tokens kept, and the share inside the kernel's band (|m - theta| < width / 2), as means over neurons."""
    band_half = mask.cfg.mask.bandwidth / 2
    n = mask.n_layers
    inside = torch.zeros(n, mask.n_neurons, dtype=torch.float64, device=_device(mask))
    kept = torch.zeros_like(inside)
    tokens = 0

    def visit(layer: int, acts: torch.Tensor) -> torch.Tensor:
        magnitude = (acts[:, first:] - mask.baseline[layer]).abs() / mask._scale(layer)
        theta = mask.threshold[layer]
        inside[layer] += ((magnitude - theta).abs() < band_half).flatten(0, 1).double().sum(0)
        kept[layer] += (magnitude > theta).flatten(0, 1).double().sum(0)
        return mask._mask_layer(layer, acts, None, training=False)[0]

    for batch in _batches(rows, batch_contexts, _device(mask)):
        forward(model, batch, mlp_post=visit)
        tokens += batch.shape[0] * (batch.shape[1] - first)
    out = []
    for layer in range(n):
        theta = mask.threshold[layer].float()
        median = float(theta.median())
        out.append({"layer": layer, "theta_q25": float(theta.quantile(0.25)), "theta_median": median,
                    "theta_q75": float(theta.quantile(0.75)), "width_over_theta": mask.cfg.mask.bandwidth / median,
                    "step_over_theta": lr / median, "kept_share": float((kept[layer] / tokens).mean()),
                    "band_share": float((inside[layer] / tokens).mean())})
    return out


@torch.no_grad()
def band_occupancy(model, mask, rows, batch_contexts: int, first: int, step_tokens: int) -> dict:
    """Per threshold, the scored tokens inside the kernel's band (|m - theta| < width / 2, the only tokens that give
    the threshold a gradient), as the number expected in one training step of ``step_tokens`` scored tokens. Shares
    of thresholds with none on ``rows``, under one a step and under ten a step; the median; under one a step by layer."""
    inside = torch.zeros(mask.n_layers, mask.n_neurons, dtype=torch.float64, device=_device(mask))
    tokens = 0

    def visit(layer: int, acts: torch.Tensor) -> torch.Tensor:
        magnitude = (acts[:, first:] - mask.baseline[layer]).abs() / mask._scale(layer)
        ratio = mask.kernel_ratio[layer] if hasattr(mask, "kernel_ratio") else 1.0
        inside[layer] += (((magnitude - mask.threshold[layer]).abs() * ratio) < mask.cfg.mask.bandwidth / 2).flatten(0, 1).double().sum(0)
        return mask._mask_layer(layer, acts, None, training=False)[0]

    for batch in _batches(rows, batch_contexts, _device(mask)):
        forward(model, batch, mlp_post=visit)
        tokens += batch.shape[0] * (batch.shape[1] - first)
    a_step = inside / tokens * step_tokens
    return {"tokens": tokens, "step_tokens": step_tokens, "thresholds": a_step.numel(),
            "share_none": float((inside == 0).double().mean()), "share_under_one_a_step": float((a_step < 1).double().mean()),
            "share_under_ten_a_step": float((a_step < 10).double().mean()), "median_a_step": float(a_step.flatten().median()),
            "mean_band_share": float((inside / tokens).mean()),
            "share_under_one_a_step_by_layer": (a_step < 1).double().mean(1).tolist()}


# ---------------------------------------------------------------------------------------------- the gradient


def _threshold_grad(mask, batch: torch.Tensor, objective=None) -> torch.Tensor:
    """The gradient training computes for the thresholds on one batch: KL alone, or with ``objective`` the whole loss."""
    mask.threshold.grad = None
    with torch.enable_grad():
        out = mask.training_step(batch)
        loss = out.task_loss if objective is None else out.task_loss + objective.loss(out.counts).to(out.task_loss.device)
        loss.backward()
    grad = mask.threshold.grad.detach().clone()
    mask.threshold.grad = None
    return grad


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def direction(model, mask, rows, batch_contexts: int, first: int, n_neurons: int, delta: float, seed: int = 0) -> dict:
    """For ``n_neurons`` drawn at random: the central difference of the KL on ``rows`` as the threshold moves by
    ``delta`` either way, against the derivative training uses (mean over the same batches). Sign agreement and
    rank correlation over the neurons whose moved threshold changed the KL."""
    batches = _batches(rows, batch_contexts, _device(mask))
    grad = sum(_threshold_grad(mask, b) for b in batches) / len(batches)
    generator = np.random.default_rng(seed)
    picks = [(int(generator.integers(mask.n_layers)), int(generator.integers(mask.n_neurons))) for _ in range(n_neurons)]
    finite, estimated = [], []
    for layer, neuron in picks:
        original = float(mask.threshold[layer, neuron])
        values = []
        for shift in (delta, -delta):
            with torch.no_grad():
                mask.threshold[layer, neuron] = original + shift
            values.append(_kl(model, mask, batches, first))
        with torch.no_grad():
            mask.threshold[layer, neuron] = original
        finite.append((values[0] - values[1]) / (2 * delta))
        estimated.append(float(grad[layer, neuron]))
    finite, estimated = np.array(finite), np.array(estimated)
    moved = finite != 0
    agree = np.sign(finite[moved]) == np.sign(estimated[moved])
    return {"neurons": n_neurons, "delta": delta, "moved": int(moved.sum()),
            "sign_agreement": float(agree.mean()) if moved.any() else float("nan"),
            "rank_correlation": _spearman(finite[moved], estimated[moved]),
            "median_abs_finite": float(np.median(np.abs(finite[moved]))) if moved.any() else 0.0,
            "median_abs_estimated": float(np.median(np.abs(estimated[moved]))) if moved.any() else 0.0}


def consistency(model, mask, rows, batch_contexts: int, objective=None) -> dict:
    """Per neuron, |mean| over spread of the per-batch gradient over the batches of ``rows``: for KL alone, and with
    ``objective`` (its multiplier as the snapshot left it) for the whole loss. Medians over neurons whose gradient
    is not always zero, and the share of those under 0.5."""
    batches = _batches(rows, batch_contexts, _device(mask))
    out = {"batches": len(batches)}
    for name, obj in (("kl", None), ("total", objective)):
        if name == "total" and objective is None:
            continue
        grads = torch.stack([_threshold_grad(mask, b, obj) for b in batches]).flatten(1).double()
        live = (grads != 0).any(0)
        mean, sd = grads[:, live].mean(0), grads[:, live].std(0)
        ratio = (mean.abs() / sd.clamp_min(1e-30)).cpu().numpy()
        out[name] = {"neurons": int(live.sum()), "median_ratio": float(np.median(ratio)),
                     "share_under_half": float((ratio < 0.5).mean())}
    return out


# ---------------------------------------------------------------------------------------------- where the damage is


def layer_damage(model, mask, start_threshold: torch.Tensor, solve_rows, score_rows, batch_contexts: int, first: int,
                 target: float) -> dict:
    """The drifted mask at K, the start's at K, and for each layer the drifted mask with that layer put back to the
    start's thresholds, at K: KL and the KL recovered."""
    drifted = mask.threshold.detach().clone()
    base = matched(model, mask, solve_rows, score_rows, batch_contexts, first, target)
    rows = []
    try:
        with torch.no_grad():
            mask.threshold.copy_(start_threshold)
        start = matched(model, mask, solve_rows, score_rows, batch_contexts, first, target)
        for layer in range(mask.n_layers):
            with torch.no_grad():
                mask.threshold.copy_(drifted)
                mask.threshold[layer] = start_threshold[layer]
            r = matched(model, mask, solve_rows, score_rows, batch_contexts, first, target)
            rows.append({"layer": layer, "kl": r["kl"], "recovered": base["kl"] - r["kl"]})
    finally:
        with torch.no_grad():
            mask.threshold.copy_(drifted)
    return {"drifted_kl": base["kl"], "start_kl": start["kl"], "layers": rows}


@torch.no_grad()
def solve_layer_counts(model, mask, rows, batch_contexts: int, first: int, targets: list[float], rounds: int = 40,
                       tolerance: float = 0.002) -> list[float]:
    """Scale each layer's thresholds so that the layer keeps ``targets[layer]`` neurons per token on ``rows``:
    bisection on each layer's log scale at once (a layer's count moves a little with the layers before it, so a
    layer can end outside ``tolerance``: the caller records the counts reached). Leaves the scaled thresholds in the
    mask; returns the counts."""
    batches = _batches(rows, batch_contexts, _device(mask))
    base = mask.threshold.detach().clone()
    n = mask.n_layers
    low, high = torch.full((n,), -8.0), torch.full((n,), 8.0)
    log_scale = torch.zeros(n)
    counts = None
    for _ in range(rounds):
        mask.threshold.copy_(base * log_scale.exp().to(base.device)[:, None])
        counts = _kl_and_counts(model, mask, batches, first)[1].mean(0).cpu()
        target = torch.tensor(targets, dtype=counts.dtype)
        if ((counts - target).abs() <= tolerance * target).all():
            break
        above = counts > target           # keeps too many: raise the thresholds
        low = torch.where(above, log_scale, low)
        high = torch.where(above, high, log_scale)
        log_scale = (low + high) / 2
    return counts.tolist()


def budgets_or_choice(model, mask, start_threshold: torch.Tensor, solve_rows, score_rows, batch_contexts: int,
                      first: int, target: float) -> dict:
    """(a) the start's thresholds at the drifted mask's per-layer counts; (b) the drifted thresholds at the start's
    per-layer counts. Both against the drifted and the start's masks at K, all scored on ``score_rows``."""
    drifted = mask.threshold.detach().clone()
    try:
        d = matched(model, mask, solve_rows, score_rows, batch_contexts, first, target)
        with torch.no_grad():
            mask.threshold.copy_(start_threshold)
        s = matched(model, mask, solve_rows, score_rows, batch_contexts, first, target)
        reached_a = solve_layer_counts(model, mask, solve_rows, batch_contexts, first, d["active_per_layer"])
        a = evaluate_mask(model, mask, score_rows, batch_contexts, bool(first), str(_device(mask)))
        with torch.no_grad():
            mask.threshold.copy_(drifted)
        reached_b = solve_layer_counts(model, mask, solve_rows, batch_contexts, first, s["active_per_layer"])
        b = evaluate_mask(model, mask, score_rows, batch_contexts, bool(first), str(_device(mask)))
    finally:
        with torch.no_grad():
            mask.threshold.copy_(drifted)
    return {"drifted": {"kl": d["kl"], "active": d["active"]}, "start": {"kl": s["kl"], "active": s["active"]},
            "start_choice_drifted_budgets": {"kl": a["kl"], "active": a["active"]},
            "drifted_choice_start_budgets": {"kl": b["kl"], "active": b["active"]},
            "per_layer": {"drifted": d["active_per_layer"], "start": s["active_per_layer"]},
            "largest_layer_miss": {"start_choice_drifted_budgets": max(abs(x / y - 1) for x, y in zip(reached_a, d["active_per_layer"])),
                                   "drifted_choice_start_budgets": max(abs(x / y - 1) for x, y in zip(reached_b, s["active_per_layer"]))}}


def starvation(model, mask, solve_rows, score_rows, batch_contexts: int, first: int, target: float) -> dict:
    """At K: the distribution of neurons kept per token (over K), the KL of the tenth of tokens with the fewest
    against the rest, and the rank correlation of count and KL over tokens."""
    solved = solve_mask_scale(model, mask, solve_rows, batch_contexts, first, target)
    mask.gate_scale = solved["gate_scale"]
    try:
        kl, counts = _kl_and_counts(model, mask, _batches(score_rows, batch_contexts, _device(mask)), first)
    finally:
        mask.gate_scale = 1.0
    total = counts.sum(-1).double().cpu().numpy() / target
    kl = kl.double().cpu().numpy()
    fewest = total <= np.quantile(total, 0.1)
    return {"count_over_k": {q: float(np.quantile(total, q)) for q in (0.01, 0.1, 0.5, 0.9, 0.99)},
            "share_under_half_k": float((total < 0.5).mean()),
            "kl_fewest_tenth": float(kl[fewest].mean()), "kl_rest": float(kl[~fewest].mean()),
            "rank_correlation_count_kl": _spearman(total, kl)}


# ---------------------------------------------------------------------------------------------- one run

SIZES = {"solve": 100, "score": 400, "damage": 200, "direction": 32, "consistency": 128, "units": 64}  # contexts


def _load_snapshot(mask, path) -> dict:
    snap = torch.load(path, map_location=_device(mask), weights_only=True)
    mask.load_state_dict(snap["trainable"])
    mask.use_averaged = False   # the thresholds as they were at that step
    mask.gate_scale = 1.0
    return snap


def diagnose(run_dir, model=None, sizes: dict | None = None, neurons: int = 200, delta: float = 0.05,
             mid_fraction: float | None = None, curve_only: bool = False) -> dict:
    """One run's snapshots, each scored at K on the same validation rows; then, unless ``curve_only``, the
    measurements at the start, at ``mid`` (the worst snapshot after warm-up, or the one nearest ``mid_fraction``
    of training) and at the end, with the layer and budget checks at ``mid``. Rows are taken from the validation
    split in turn, so that no two measurements share rows: solving, scoring, direction, consistency, units."""
    from pathlib import Path

    from lsae.build import build_objective
    from lsae.evaluation.mask import mask_budget
    from lsae.run import load_run

    sizes = {**SIZES, **(sizes or {})}
    run_dir = Path(run_dir)
    cfg, store, model, mask = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    batch = cfg.eval.batch_contexts
    target = mask_budget(cfg)
    val = store.rows(cfg.data.val)
    cuts = np.cumsum([0] + [sizes[k] for k in ("solve", "score", "direction", "consistency", "units")])
    if cuts[-1] > val.shape[0]:
        raise ValueError(f"the validation split has {val.shape[0]} rows; the diagnosis needs {cuts[-1]}")
    solve, score, along, spread, unit_rows = (val[cuts[i]:cuts[i + 1]] for i in range(5))
    snaps = sorted((run_dir / "snapshots").glob("step-*.pt"))
    if not snaps:
        raise ValueError(f"{run_dir.name} has no snapshots")

    trajectory = []
    for path in snaps:
        snap = _load_snapshot(mask, path)
        r = matched(model, mask, solve, score, batch, first, target)
        trajectory.append({"step": snap["step"], "kl": r["kl"], "active": r["active"], "gate_scale": r["gate_scale"],
                           "multiplier": [s.get("value") for s in snap["objective"]] if snap.get("objective") else None})
    out = {"run": run_dir.name, "target": target, "sizes": sizes, "trajectory": trajectory}
    if curve_only:
        return out

    n_steps = trajectory[-1]["step"]
    if mid_fraction is None:
        mid = max((p for p in trajectory if p["step"] > cfg.optim.warmup_steps), key=lambda p: p["kl"])["step"]
    else:
        mid = min(trajectory, key=lambda p: abs(p["step"] - mid_fraction * n_steps))["step"]
    points = {"start": trajectory[0]["step"], "mid": mid, "end": n_steps}
    by_step = {int(torch.load(p, weights_only=True, map_location="cpu")["step"]): p for p in snaps}
    start_threshold = torch.load(by_step[points["start"]], map_location=_device(mask), weights_only=True)["trainable"]["threshold"]
    measured = {}
    for name, step in points.items():
        snap = _load_snapshot(mask, by_step[step])
        objective = build_objective(cfg.objective)
        if snap.get("objective"):
            objective.load_state(snap["objective"])
        m = {"units": units(model, mask, unit_rows, batch, first, cfg.optim.lr),
             "direction": direction(model, mask, along, batch, first, neurons, delta),
             "consistency": consistency(model, mask, spread, batch, objective),
             "starvation": starvation(model, mask, solve, score, batch, first, target)}
        if name == "mid":
            m["layer_damage"] = layer_damage(model, mask, start_threshold, solve, score[:sizes["damage"]], batch, first, target)
            m["budgets_or_choice"] = budgets_or_choice(model, mask, start_threshold, solve, score, batch, first, target)
        measured[name] = m
    out.update({"points": points, "measured": measured})
    return out


def validation_at_k(run_dir, model=None, solve_contexts: int = 400, contexts: int = 600) -> dict:
    """A finished mask run at K on its validation rows: the common scale solved on the first ``solve_contexts``
    (as the matched scoring solves), then the next ``contexts`` scored; written to ``validation_matched.json`` beside
    its final.json, which is left as it is (``merge_validation`` adds it on the laptop after fetching). Chooses between
    settings without touching the test rows."""
    import json
    from pathlib import Path

    from lsae.evaluation.mask import mask_budget
    from lsae.run import load_run

    run_dir = Path(run_dir)
    cfg, store, model, mask = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    val = store.rows(cfg.data.val)
    if solve_contexts + contexts > val.shape[0]:
        raise ValueError(f"the validation split has {val.shape[0]} rows; {solve_contexts + contexts} asked")
    r = matched(model, mask, val[:solve_contexts], val[solve_contexts:solve_contexts + contexts], cfg.eval.batch_contexts,
                first, mask_budget(cfg))
    out = {"kl": r["kl"], "active": r["active"], "gate_scale": r["gate_scale"],
           "solved_on": [0, solve_contexts], "scored": [solve_contexts, solve_contexts + contexts]}
    (run_dir / "validation_matched.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def merge_validation(run_dir) -> None:
    """Add a run's ``validation_matched.json`` to its final.json as ``validation_matched``."""
    import json
    from pathlib import Path

    run_dir = Path(run_dir)
    path = run_dir / "final.json"
    final = json.loads(path.read_text())
    final["validation_matched"] = json.loads((run_dir / "validation_matched.json").read_text())
    path.write_text(json.dumps(final, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------- one-run plan, wave 1


def one_step(model, mask, objective, train_rows, solve_rows, score_rows, batch_contexts: int, first: int, target: float,
             rates=(0.003, 0.01, 0.03, 0.1, 0.3), warm: int = 100, batches: int = 20, averaged: int = 200,
             raw_moves=(0.001, 0.003, 0.01), betas=(0.9, 0.999), eps: float = 1e-8, gap: int = 20, groups: int = 4,
             tolerance: float = 1e-5) -> dict:
    """The one-step test on frozen thresholds. Adam's two running averages watch ``warm`` training batches without
    anything moving. Then, with the change in KL at K on fixed validation rows as the measure (the count matched to
    ``tolerance``, far tighter than the scoring's 0.1%, so that matching does not hide a small step's effect), and
    the step undone each time:
    - real: ``batches`` measured batches, with ``gap`` unmeasured batches watched between them so that successive
      measured steps do not share their momentum; at each, one Adam step at each rate;
    - averaged: for each of ``groups`` disjoint sets of ``averaged`` batches, the mean gradient scaled by Adam's
      second moment (no momentum: it is already a mean), one step at each rate;
    - raw: the same mean gradients applied directly, scaled so that the largest threshold move is each of ``raw_moves``.
    The gradient is the whole training loss's (KL and the count's hinge at ``objective``'s multiplier). Means and
    standard errors are over measured batches (real) and over groups (averaged, raw); ``lag1`` is the correlation of
    successive real changes. For the real step the share of (token, neuron) pairs whose state flips and the median
    relative change of a neuron's count are recorded on the first measured batch, at the training gate.
    ``hinge_on_share``: the share of batches whose count was over K, where the count term has a gradient."""
    device = _device(mask)
    stream = _batches(train_rows, batch_contexts, device)
    needed = warm + batches * (gap + 1) + groups * averaged
    if len(stream) < needed:
        raise ValueError(f"the one-step test needs {needed} training batches; {len(stream)} given")
    theta = mask.threshold.detach().clone()
    m, v = torch.zeros_like(theta), torch.zeros_like(theta)
    t, hinge = 0, []

    def grad(tokens):
        with torch.no_grad():
            hinge.append(float(mask.masked_logits(tokens)[1][:, first:].sum(-1).mean()) > target)
        return _threshold_grad(mask, tokens, objective)

    def watch(g):
        nonlocal m, v, t
        t += 1
        m = betas[0] * m + (1 - betas[0]) * g
        v = betas[1] * v + (1 - betas[1]) * g * g

    def second():
        return (v / (1 - betas[1] ** t)).sqrt() + eps

    def at(new_theta) -> float:
        with torch.no_grad():
            mask.threshold.copy_(new_theta.clamp_min(0.0))
        try:
            return matched(model, mask, solve_rows, score_rows, batch_contexts, first, target, tolerance)["kl"]
        finally:
            with torch.no_grad():
                mask.threshold.copy_(theta)

    def flips(tokens, new_theta) -> tuple[float, float]:
        with torch.no_grad():
            before = mask.kept(tokens)[:, first:]
            mask.threshold.copy_(new_theta.clamp_min(0.0))
            try:
                after = mask.kept(tokens)[:, first:]
            finally:
                mask.threshold.copy_(theta)
        counts_before, counts_after = before.flatten(0, 1).double().sum(0), after.flatten(0, 1).double().sum(0)
        relative = ((counts_after - counts_before).abs() / counts_before.clamp_min(1.0)).flatten()
        return float((before != after).double().mean()), float(relative.median())

    def summary(values) -> dict:
        values = np.array(values, dtype=float)
        se = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else float("nan")
        return {"mean": float(values.mean()), "standard_error": se}

    position = 0
    for tokens in stream[:warm]:
        watch(grad(tokens))
    position = warm
    base = at(theta)
    flip_floor = flips(stream[warm], theta)[0]   # the same thresholds twice: any flip here is the forward pass's own
    real = {rate: {"rate": rate, "changes": []} for rate in rates}
    for index in range(batches):
        for tokens in stream[position:position + gap]:
            watch(grad(tokens))
        tokens = stream[position + gap]
        position += gap + 1
        watch(grad(tokens))
        step = (m / (1 - betas[0] ** t)) / second()
        for rate in rates:
            real[rate]["changes"].append(at(theta - rate * step) - base)
            if index == 0:
                real[rate]["flipped_share"], real[rate]["median_relative_count_change"] = flips(tokens, theta - rate * step)
    for row in real.values():
        row.update(summary(row["changes"]))
        c = np.array(row["changes"])
        row["lag1"] = float(np.corrcoef(c[:-1], c[1:])[0, 1]) if len(c) > 2 and c.std() > 0 else float("nan")
    out_averaged = {rate: {"rate": rate, "changes": []} for rate in rates}
    out_raw = {move: {"move": move, "changes": [], "median_move": []} for move in raw_moves}
    for _ in range(groups):
        mean_grad = sum(grad(tokens) for tokens in stream[position:position + averaged]) / averaged
        position += averaged
        scaled = mean_grad / second()
        for rate in rates:
            out_averaged[rate]["changes"].append(at(theta - rate * scaled) - base)
        largest = float(mean_grad.abs().max())
        for move in raw_moves:
            delta = (move / largest) * mean_grad if largest > 0 else torch.zeros_like(mean_grad)
            out_raw[move]["changes"].append(at(theta - delta) - base)
            out_raw[move]["median_move"].append(float(delta.abs().median()))
    for row in list(out_averaged.values()) + list(out_raw.values()):
        row.update(summary(row["changes"]))
    return {"base_kl": base, "tolerance": tolerance, "hinge_on_share": float(np.mean(hinge)), "flip_floor": flip_floor,
            "counts": {"warm": warm, "batches": batches, "averaged": averaged, "gap": gap, "groups": groups},
            "real": list(real.values()), "averaged": list(out_averaged.values()), "raw": list(out_raw.values())}


def which_tokens(model, mask, solve_rows, score_rows, batch_contexts: int, first: int, target: float) -> dict:
    """At K: the share of the summed KL that the worst 1% and 10% of tokens carry, and the mean KL at each position."""
    solved = solve_mask_scale(model, mask, solve_rows, batch_contexts, first, target)
    mask.gate_scale = solved["gate_scale"]
    try:
        kl, _ = _kl_and_counts(model, mask, _batches(score_rows, batch_contexts, _device(mask)), first)
    finally:
        mask.gate_scale = 1.0
    kl = kl.double().cpu()
    ordered = kl.sort(descending=True).values
    n = ordered.numel()
    positions = score_rows.shape[1] - first
    by_position = kl.view(-1, positions).mean(0)
    return {"kl": float(kl.mean()), "tokens": n,
            "worst_1pct_share": float(ordered[:max(1, n // 100)].sum() / ordered.sum()),
            "worst_10pct_share": float(ordered[:max(1, n // 10)].sum() / ordered.sum()),
            "kl_by_position": by_position.tolist()}


def _run_parts(run_dir, model, sizes):
    from pathlib import Path

    from lsae.evaluation.mask import mask_budget
    from lsae.run import load_run

    sizes = {**SIZES, **(sizes or {})}
    run_dir = Path(run_dir)
    cfg, store, model, mask = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    val = store.rows(cfg.data.val)
    solve, score = val[:sizes["solve"]], val[sizes["solve"]:sizes["solve"] + sizes["score"]]
    return run_dir, cfg, store, model, mask, first, solve, score, mask_budget(cfg)


def averaged_snapshots(run_dir, model=None, steps=(), sizes: dict | None = None) -> dict:
    """The mask whose thresholds are the mean of the named snapshots', scored at K beside each of them."""
    run_dir, cfg, _, model, mask, first, solve, score, target = _run_parts(run_dir, model, sizes)
    batch = cfg.eval.batch_contexts
    rows, total = [], None
    for step in steps:
        _load_snapshot(mask, run_dir / "snapshots" / f"step-{step:06d}.pt")
        r = matched(model, mask, solve, score, batch, first, target)
        rows.append({"step": step, "kl": r["kl"], "active": r["active"]})
        total = mask.threshold.detach().double().clone() if total is None else total + mask.threshold.detach().double()
    with torch.no_grad():
        mask.threshold.copy_((total / len(steps)).to(mask.threshold.dtype))
    r = matched(model, mask, solve, score, batch, first, target)
    return {"run": run_dir.name, "snapshots": rows, "averaged": {"kl": r["kl"], "active": r["active"]}}


def movement(first_state: dict, last_state: dict, steps: int) -> dict:
    """From an instrumented run's first and last states: how often a threshold's update reversed, and its net
    movement over the distance it travelled; medians over thresholds that moved, and the share with net under a
    tenth of the path."""
    path = last_state["path_length"].double().flatten()
    moved = path > 0
    net = (last_state["threshold"].double() - first_state["threshold"].double()).abs().flatten()[moved]
    ratio = (net / path[moved]).clamp(max=1.0)
    reversal = last_state["reversals"].double().flatten()[moved] / max(1, steps - 1)
    return {"thresholds": int(moved.sum()), "median_reversal_rate": float(reversal.median()),
            "median_net_over_path": float(ratio.median()), "share_net_under_tenth": float((ratio < 0.1).double().mean()),
            "median_path": float(path[moved].median())}
