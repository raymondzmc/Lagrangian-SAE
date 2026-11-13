"""Straight-through estimators for thresholded units.

A unit with pre-activation z and threshold theta outputs ``z * H(z - theta)`` and is
counted as active when ``z > theta``. Both are piecewise constant in theta, so their
derivatives with respect to theta are replaced by kernel estimates with a rectangle
kernel of width ``bandwidth`` (Rajamanoharan et al. 2024, arXiv 2407.14435):

    d/dtheta [z H(z - theta)]  :=  -(theta / eps) K((z - theta) / eps)
    d/dtheta [H(z - theta)]    :=  -(1 / eps)     K((z - theta) / eps)

with ``K(u) = 1`` for ``|u| < 1/2`` and 0 otherwise. Averaged over a batch these
estimate the derivatives of the expected output and of the firing probability.
The count sends no gradient to z; the output sends the ordinary gate gradient.

With ``pre_gradient`` the same kernel estimates are also passed to z, with the opposite
sign (the gate depends on z - theta only): the count then moves the encoder as well as
the thresholds. Not in the paper; tried in the small-scale screen.
"""

import torch


def _in_window(z: torch.Tensor, theta: torch.Tensor, bandwidth: float) -> torch.Tensor:
    u = (z - theta) / bandwidth
    return (u > -0.5) & (u < 0.5)


def _sum_to_threshold_shape(grad: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    return grad.sum_to_size(theta.shape)


class _JumpReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, theta, bandwidth, pre_gradient):
        ctx.save_for_backward(z, theta)
        ctx.bandwidth, ctx.pre_gradient = float(bandwidth), bool(pre_gradient)
        return z * (z > theta)

    @staticmethod
    def backward(ctx, grad_out):
        z, theta = ctx.saved_tensors
        grad_z = grad_out * (z > theta)
        kernel = _in_window(z, theta, ctx.bandwidth)
        grad_theta = -(theta / ctx.bandwidth) * kernel * grad_out
        if ctx.pre_gradient:
            grad_z = grad_z - grad_theta
        return grad_z, _sum_to_threshold_shape(grad_theta, theta), None, None


class _Step(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, theta, bandwidth, pre_gradient):
        ctx.save_for_backward(z, theta)
        ctx.bandwidth, ctx.pre_gradient = float(bandwidth), bool(pre_gradient)
        return (z > theta).to(z.dtype)

    @staticmethod
    def backward(ctx, grad_out):
        z, theta = ctx.saved_tensors
        kernel = _in_window(z, theta, ctx.bandwidth)
        grad_theta = -(1.0 / ctx.bandwidth) * kernel * grad_out
        grad_z = -grad_theta if ctx.pre_gradient else None
        return grad_z, _sum_to_threshold_shape(grad_theta, theta), None, None


def jumprelu(z: torch.Tensor, theta: torch.Tensor, bandwidth: float, pre_gradient: bool = False) -> torch.Tensor:
    """``z * H(z - theta)``; z has shape [..., n], theta has shape [n]."""
    return _JumpReLU.apply(z, theta, bandwidth, pre_gradient)


def step(z: torch.Tensor, theta: torch.Tensor, bandwidth: float, pre_gradient: bool = False) -> torch.Tensor:
    """``H(z - theta)`` as floats, with the kernel estimate as its threshold gradient."""
    return _Step.apply(z, theta, bandwidth, pre_gradient)
