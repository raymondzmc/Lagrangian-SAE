"""The registered estimates of a per-unit score, and the paired bootstrap over units.

A score is one number per drawn unit per arm (``nan`` where the arm gives none, for example a unit it never keeps on
the scoring text). The pool's draws are made in each layer with probability ``q`` (``pool.draw``), so for an arm with
usage ``u`` of each drawn unit:

- weighted by usage (the unit behind a random kept firing of that arm): weights ``u / q``;
- uniform over units: weights ``1 / q``;
- with fixed layer weights: the usage-weighted mean of each layer, then the plain mean over layers.

Differences between two arms are paired: the same draws, each arm with its own weights. The bootstrap resamples draws
within layers (the unit is what is resampled, never a firing).
"""

import numpy as np


def ratio(score: np.ndarray, weight: np.ndarray) -> float:
    """sum(w s) / sum(w) over the draws with a score."""
    ok = np.isfinite(score) & (weight > 0)
    total = weight[ok].sum()
    return float((weight[ok] * score[ok]).sum() / total) if total > 0 else float("nan")


def layer_fixed(score: np.ndarray, weight: np.ndarray, layer: np.ndarray) -> float:
    values = [ratio(score[layer == l], weight[layer == l]) for l in np.unique(layer)]
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def effective_n(weight: np.ndarray) -> float:
    total = weight.sum()
    return float(total**2 / (weight**2).sum()) if total > 0 else 0.0


def estimates(score: np.ndarray, usage: np.ndarray, q: np.ndarray, layer: np.ndarray) -> dict:
    """Every registered estimate of one arm's score."""
    by_usage, uniform = usage / q, 1.0 / q
    heavy = usage >= np.quantile(usage, 0.99) if len(usage) else np.zeros(0, bool)
    return {"usage_weighted": ratio(score, by_usage),
            "uniform_over_units": ratio(score, uniform),
            "fixed_layer_weights": layer_fixed(score, by_usage, layer),
            "without_top_1pct_by_usage": ratio(score[~heavy], by_usage[~heavy]),
            "draws": int(len(score)), "scored": int(np.isfinite(score).sum()),
            "effective_units": effective_n(np.where(np.isfinite(score), by_usage, 0.0))}


def by_keep_rate(score: np.ndarray, usage: np.ndarray, q: np.ndarray, groups: int = 10) -> list[dict]:
    """The usage-weighted score by decile of the unit's usage (its keep rate up to a constant) in this arm."""
    ok = np.isfinite(score) & (usage > 0)
    if ok.sum() < groups:
        return []
    order = np.argsort(usage[ok], kind="stable")
    out = []
    for part in np.array_split(order, groups):
        s, u, p = score[ok][part], usage[ok][part], q[ok][part]
        out.append({"usage_low": float(u.min()), "usage_high": float(u.max()), "score": ratio(s, u / p), "units": int(len(part))})
    return out


def paired(score_a: np.ndarray, score_b: np.ndarray, usage_a: np.ndarray, usage_b: np.ndarray, q: np.ndarray,
           layer: np.ndarray, estimate: str = "usage_weighted", draws: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Arm a less arm b on one estimate, with a bootstrap interval over units within layers."""

    def one(index: np.ndarray) -> float:
        sa, sb, ua, ub, p, l = score_a[index], score_b[index], usage_a[index], usage_b[index], q[index], layer[index]
        if estimate == "usage_weighted":
            return ratio(sa, ua / p) - ratio(sb, ub / p)
        if estimate == "uniform_over_units":
            return ratio(sa, 1 / p) - ratio(sb, 1 / p)
        if estimate == "fixed_layer_weights":
            return layer_fixed(sa, ua / p, l) - layer_fixed(sb, ub / p, l)
        raise ValueError(estimate)

    everything = np.arange(len(q))
    generator = np.random.default_rng(seed)
    members = [everything[layer == l] for l in np.unique(layer)]
    boot = np.array([one(np.concatenate([generator.choice(m, size=len(m), replace=True) for m in members])) for _ in range(draws)])
    boot = boot[np.isfinite(boot)]
    tail = (1 - level) / 2
    return {"difference": one(everything), "low": float(np.quantile(boot, tail)), "high": float(np.quantile(boot, 1 - tail)),
            "estimate": estimate, "level": level}


def reading(result: dict, margin: float = 0.0) -> str:
    """ahead / behind when the interval is clear of zero and the difference is at least the margin; else level."""
    if result["low"] > 0 and result["difference"] >= margin:
        return "ahead"
    if result["high"] < 0 and result["difference"] <= -margin:
        return "behind"
    return "level"


def mean_over_seeds(scores: list[np.ndarray]) -> np.ndarray:
    """A unit's score averaged over the seeds that have one."""
    stacked = np.stack(scores)
    count = np.isfinite(stacked).sum(0)
    return np.where(count > 0, np.nansum(stacked, 0) / np.maximum(count, 1), np.nan)
