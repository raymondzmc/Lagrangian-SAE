"""Sparsity penalties on a per-token count.

``count`` is the number of active units per token (shape [tokens]), differentiable
through the step estimator. ``sense`` is +1 when the target is a budget (count should
not exceed it) and -1 when it is a floor.
"""

import torch


def relative_violation(mean_count, target: float, sense: int):
    """Signed distance past the target, as a fraction of the target."""
    return sense * (mean_count - target) / target


def hinge(count: torch.Tensor, coefficient: float, target: float, sense: int, rho: float) -> torch.Tensor:
    """``coefficient * phi + (rho / 2) * phi**2`` with ``phi = max(0, violation)`` of the batch mean.

    With a multiplier as the coefficient this is the paper's loss term; with a constant
    it is the fixed hinge.
    """
    phi = torch.relu(relative_violation(count.mean(), target, sense))
    return coefficient * phi + 0.5 * rho * phi**2


def relative(count: torch.Tensor, coefficient: float, target: float, sense: int) -> torch.Tensor:
    """``coefficient * violation`` of the batch mean, on both sides of the target.

    The term of an equality constraint: with a multiplier that may be negative, a count
    under its target is pushed up as one over it is pushed down.
    """
    return coefficient * relative_violation(count.mean(), target, sense)


def linear(count: torch.Tensor, coefficient: float) -> torch.Tensor:
    """``coefficient * L0``: the plain L0 penalty."""
    return coefficient * count.mean()


def quadratic_target(count: torch.Tensor, coefficient: float, target: float) -> torch.Tensor:
    """Per-token quadratic penalty around a target, as shipped in SAELens for Gemma Scope 2.

    sae_lens/saes/jumprelu_sae.py at 49261ae, mode ``quadratic``:
    ``per_item = 2 / target_l0 * (l0 - target_l0) ** 2``, loss ``(coef * per_item).mean()``.
    """
    return (coefficient * (2.0 / target) * (count - target) ** 2).mean()
