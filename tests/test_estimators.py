"""The straight-through estimators, checked against their definitions.

Source of the definitions: Rajamanoharan et al. 2024 (arXiv 2407.14435), eq. 11-12,
and the same functions in SAELens (sae_lens/saes/jumprelu_sae.py at 49261ae).
"""

import math

import torch

from lsae.objectives.estimators import jumprelu, step


def test_jumprelu_keeps_values_strictly_above_threshold():
    z = torch.tensor([[0.5, 1.5, -1.0], [2.0, 1.0, 3.0]])
    theta = torch.tensor([1.0, 1.0, 1.0])
    out = jumprelu(z, theta, bandwidth=0.1)
    assert out.tolist() == [[0.0, 1.5, 0.0], [2.0, 0.0, 3.0]]


def test_step_counts_values_strictly_above_threshold():
    z = torch.tensor([[0.5, 1.5, -1.0], [2.0, 1.0, 3.0]])
    theta = torch.tensor([1.0, 1.0, 1.0])
    out = step(z, theta, bandwidth=0.1)
    assert out.tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0]]


def test_jumprelu_gradient_to_inputs_is_the_gate():
    z = torch.tensor([[0.5, 1.5], [2.0, 1.02]], requires_grad=True)
    theta = torch.tensor([1.0, 1.0])
    upstream = torch.tensor([[3.0, 5.0], [7.0, 11.0]])
    (jumprelu(z, theta, bandwidth=0.1) * upstream).sum().backward()
    assert z.grad.tolist() == [[0.0, 5.0], [7.0, 11.0]]


def test_jumprelu_threshold_gradient_is_minus_theta_over_eps_inside_the_window():
    eps = 0.1
    theta = torch.tensor([1.0, 2.0], requires_grad=True)
    # column 0: 1.02 and 0.97 are inside |z - theta| < eps/2, 1.2 is outside
    # column 1: 2.04 inside, 1.9 and 3.0 outside
    z = torch.tensor([[1.02, 2.04], [0.97, 1.9], [1.2, 3.0]])
    upstream = torch.tensor([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]])
    (jumprelu(z, theta, bandwidth=eps) * upstream).sum().backward()
    expected = [-(1.0 / eps) * (1.0 + 2.0), -(2.0 / eps) * 10.0]
    assert torch.allclose(theta.grad, torch.tensor(expected))


def test_step_threshold_gradient_is_minus_one_over_eps_inside_the_window():
    eps = 0.1
    theta = torch.tensor([1.0, 2.0], requires_grad=True)
    z = torch.tensor([[1.02, 2.04], [0.97, 1.9], [1.2, 3.0]])
    upstream = torch.tensor([[1.0, 10.0], [2.0, 20.0], [4.0, 40.0]])
    (step(z, theta, bandwidth=eps) * upstream).sum().backward()
    expected = [-(1.0 / eps) * (1.0 + 2.0), -(1.0 / eps) * 10.0]
    assert torch.allclose(theta.grad, torch.tensor(expected))


def test_step_sends_no_gradient_to_inputs():
    z = torch.tensor([[1.02, 0.97]], requires_grad=True)
    theta = torch.tensor([1.0, 1.0], requires_grad=True)
    step(z, theta, bandwidth=0.1).sum().backward()
    assert z.grad is None or torch.count_nonzero(z.grad) == 0
    assert torch.count_nonzero(theta.grad) == 2


def test_window_edges_are_excluded():
    eps = 0.5
    theta = torch.tensor([1.0], requires_grad=True)
    z = torch.tensor([[1.25], [0.75]])  # exactly eps/2 away on each side
    step(z, theta, bandwidth=eps).sum().backward()
    assert theta.grad.item() == 0.0


def test_step_estimator_estimates_the_derivative_of_the_firing_probability():
    # For z ~ N(0, 1): d/dtheta P(z > theta) = -pdf(theta).
    torch.manual_seed(0)
    theta_value, eps, n = 0.5, 0.05, 2_000_000
    theta = torch.tensor([theta_value], requires_grad=True)
    z = torch.randn(n, 1)
    step(z, theta, bandwidth=eps).mean().backward()
    pdf = math.exp(-theta_value**2 / 2) / math.sqrt(2 * math.pi)
    assert abs(theta.grad.item() - (-pdf)) < 0.02 * pdf


def test_jumprelu_estimator_estimates_the_derivative_of_the_expected_output():
    # For z ~ N(0, 1): d/dtheta E[z 1(z > theta)] = -theta pdf(theta).
    torch.manual_seed(0)
    theta_value, eps, n = 0.5, 0.05, 2_000_000
    theta = torch.tensor([theta_value], requires_grad=True)
    z = torch.randn(n, 1)
    jumprelu(z, theta, bandwidth=eps).mean().backward()
    pdf = math.exp(-theta_value**2 / 2) / math.sqrt(2 * math.pi)
    assert abs(theta.grad.item() - (-theta_value * pdf)) < 0.02 * theta_value * pdf


# ------------------------------------------------ the gate's gradient passed on to the pre-activations


def test_with_the_pre_gradient_the_step_sends_inputs_minus_its_threshold_gradient():
    z = torch.tensor([[0.5, 1.02], [0.97, 1.5]], requires_grad=True)
    theta = torch.tensor([1.0, 1.0], requires_grad=True)
    upstream = torch.tensor([[3.0, 5.0], [7.0, 11.0]])
    (step(z, theta, bandwidth=0.1, pre_gradient=True) * upstream).sum().backward()
    # inside the window (|z - theta| < 0.05): upstream / bandwidth; outside: nothing
    assert z.grad.tolist() == [[0.0, 50.0], [70.0, 0.0]]
    assert theta.grad.tolist() == [-70.0, -50.0]


def test_with_the_pre_gradient_jumprelu_adds_the_kernel_term_to_the_gate():
    z = torch.tensor([[0.5, 1.02], [0.97, 1.5]], requires_grad=True)
    theta = torch.tensor([1.0, 1.0], requires_grad=True)
    upstream = torch.tensor([[3.0, 5.0], [7.0, 11.0]])
    (jumprelu(z, theta, bandwidth=0.1, pre_gradient=True) * upstream).sum().backward()
    # gate (z > theta) plus (theta / bandwidth) inside the window
    assert torch.allclose(z.grad, torch.tensor([[0.0, 5.0 + 50.0], [70.0, 11.0]]))
    assert torch.allclose(theta.grad, torch.tensor([-70.0, -50.0]))


def test_without_the_pre_gradient_nothing_changes():
    z = torch.tensor([[0.5, 1.02], [0.97, 1.5]], requires_grad=True)
    theta = torch.tensor([1.0, 1.0], requires_grad=True)
    step(z, theta, bandwidth=0.1).sum().backward()
    assert z.grad is None
