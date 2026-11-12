"""T2: how much a global L0 budget across layers could lower total error.

Per layer the error is modelled as ``FVU_l(k) = c_l * k ** (-beta_l)``, fitted by least
squares in log-log space. The allocation minimises ``sum_l FVU_l(k_l)`` subject to
``sum_l k_l = K``. At the optimum the marginal gain ``-dFVU_l/dk_l`` is the same in
every layer; that common value is the price of one active latent, found by bisection.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class Fit:
    c: float
    beta: float
    r2: float


@dataclass
class Allocation:
    k: list[float]
    price: float  # marginal error reduction per active latent at the optimum
    optimal: float  # summed error at the optimum
    equal: float  # summed error with K / layers in every layer
    gain: float  # 1 - optimal / equal


def fit_power_law(k, fvu) -> Fit:
    x, y = np.log(np.asarray(k, dtype=float)), np.log(np.asarray(fvu, dtype=float))
    slope, intercept = np.polyfit(x, y, 1)
    residual = y - (slope * x + intercept)
    total = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - (residual**2).sum() / total if total > 0 else 1.0
    return Fit(c=float(np.exp(intercept)), beta=float(-slope), r2=float(r2))


def _summed_error(c, beta, k) -> float:
    return float(sum(ci * ki ** -bi for ci, bi, ki in zip(c, beta, k)))


def allocate_common_beta(c, K: float, beta: float) -> tuple[list[float], float]:
    """Closed form for one shared exponent: k_l is proportional to c_l ** (1 / (1 + beta))."""
    weights = [ci ** (1.0 / (1.0 + beta)) for ci in c]
    k = [K * w / sum(weights) for w in weights]
    betas = [beta] * len(c)
    equal = _summed_error(c, betas, [K / len(c)] * len(c))
    return k, 1.0 - _summed_error(c, betas, k) / equal


def allocate(c, beta, K: float) -> Allocation:
    """General case: one exponent per layer, solved by bisection on the common price."""
    c, beta = [float(x) for x in c], [float(x) for x in beta]

    def k_at(price: float) -> list[float]:
        # beta_l c_l k^(-beta_l - 1) = price
        return [(bi * ci / price) ** (1.0 / (1.0 + bi)) for ci, bi in zip(c, beta)]

    low, high = 1e-300, 1.0
    while sum(k_at(high)) > K:  # raise the price until the layers together want less than K
        high *= 2.0
    for _ in range(400):
        mid = (low * high) ** 0.5 if low > 0 else high / 2.0
        if sum(k_at(mid)) > K:
            low = mid
        else:
            high = mid
    price = (low * high) ** 0.5
    k = k_at(price)
    scale = K / sum(k)  # remove the last rounding error so the budget is met exactly
    k = [ki * scale for ki in k]
    equal = _summed_error(c, beta, [K / len(c)] * len(c))
    optimal = _summed_error(c, beta, k)
    return Allocation(k=k, price=price, optimal=optimal, equal=equal, gain=1.0 - optimal / equal)


def t2_report(points: list[dict], per_layer_budgets: list[float], error: str = "fvu") -> dict:
    """Fits and allocations for every method in ``points``.

    Each point is ``{"method", "layer", "l0", "explained_variance"}`` with the realised
    L0. The total budget for a per-layer budget b is b times the number of layers.
    A row is marked extrapolated when some layer is given a k outside the range of L0
    that layer was measured at.

    ``error`` is what is summed over layers: ``"fvu"``, the unexplained variance, or
    ``"ce_delta"``, the increase in the model's loss with that layer's reconstruction
    spliced in (each point then also has ``"ce_delta"``), which weighs a layer by what
    its error costs the model.
    """
    if error not in ("fvu", "ce_delta"):
        raise ValueError(f"unknown error measure {error!r}")
    fits, rows = [], []
    for method in sorted({p["method"] for p in points}):
        by_layer: dict = {}
        for p in points:
            if p["method"] == method:
                value = 1.0 - p["explained_variance"] if error == "fvu" else p["ce_delta"]
                by_layer.setdefault(p["layer"], []).append((p["l0"], value))
        layers = sorted(by_layer)
        layer_fits = {}
        for layer in layers:
            k, fvu = zip(*sorted(by_layer[layer]))
            fit = fit_power_law(k, fvu)
            layer_fits[layer] = (fit, min(k), max(k))
            fits.append({"method": method, "layer": layer, "c": fit.c, "beta": fit.beta, "r2": fit.r2,
                         "points": len(k)})
        for budget in per_layer_budgets:
            result = allocate([layer_fits[l][0].c for l in layers], [layer_fits[l][0].beta for l in layers],
                              budget * len(layers))
            outside = any(not layer_fits[l][1] <= k <= layer_fits[l][2] for l, k in zip(layers, result.k))
            rows.append({"method": method, "per_layer_budget": budget, "total_budget": budget * len(layers),
                         "k": dict(zip(layers, result.k)), "price": result.price, "gain": result.gain,
                         "extrapolated": outside})
    return {"fits": fits, "rows": rows}


def t2_outcome(gains: list[float]) -> str:
    """The reading rule of T2, applied to the predicted gains of all methods and budgets."""
    low, high = min(gains), max(gains)
    span = f"predicted gain {low:.1%} to {high:.1%}"
    if high < 0.05:
        return f"supporting section: {span}, under 5% everywhere; report it as a price curve"
    if low >= 0.05:
        return f"worth one trained confirmation: {span}, at least 5% everywhere"
    return f"mixed: {span}; report the range and treat it as a supporting section"
