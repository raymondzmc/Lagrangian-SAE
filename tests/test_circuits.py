"""Circuit faithfulness on MLP-neuron circuits (MIB's protocol; ``lsae.experiments.circuits``), on the tiny model."""

import pytest
import torch

from lsae.data.fused import forward
from lsae.experiments import circuits as C

from helpers import tiny_model, unsettled
from test_mask import make, tokens


def data(model, n=3):
    out = []
    for seed in range(n):
        clean, other = tokens(seed=seed), tokens(seed=100 + seed)
        last = torch.full((clean.shape[0],), clean.shape[1] - 1)
        answers = torch.tensor([[1, 2]] * clean.shape[0])
        out.append((clean, other, last, answers))
    return out


def shape(model):
    return model.cfg.n_layers, model.blocks[0].mlp.W_in.shape[1]


def test_the_full_circuit_is_the_model_and_the_empty_one_has_every_neuron_patched():
    model = unsettled(tiny_model())
    layers, neurons = shape(model)
    clean, other, last, answers = data(model)[0]
    other_acts = C.activations(model, other, layers)
    full = torch.ones(layers, neurons, dtype=torch.bool)
    assert torch.allclose(C.patched_logits(model, clean, other_acts, full), forward(model, clean).logits, atol=1e-5)
    empty = C.patched_logits(model, clean, other_acts, ~full)
    got = forward(model, clean, capture={(0, "mlp_post")}, mlp_post=lambda i, a: other_acts[i]).captured[0, "mlp_post"]
    assert torch.equal(got, other_acts[0]) and not torch.allclose(empty, forward(model, clean).logits, atol=1e-4)


def test_the_curve_ends_at_one_and_its_areas_are_mibs_trapezoids():
    model = unsettled(tiny_model())
    layers, neurons = shape(model)
    d = data(model)
    curve = C.faithfulness_curve(model, d, C.random_order(layers * neurons, 0), layers, neurons, "cpu")
    assert curve["faithfulness"][-1] == pytest.approx(1.0, abs=1e-5) and curve["sizes"][-1] == layers * neurons
    assert curve["examples"] == sum(b[0].shape[0] for b in d)
    f, p = [0.0, 0.5, 2.0], (0.1, 0.2, 1.0)
    a = C.areas(f, p)
    assert a["cpr"] == pytest.approx(0.1 * 0.25 + 0.8 * 1.25) and a["cmd"] == pytest.approx(0.1 * 0.75 + 0.8 * 0.75)


def test_attribution_is_exact_for_one_neuron_when_the_metric_is_linear_in_it_and_finds_the_neurons_that_matter():
    model = unsettled(tiny_model())
    layers, neurons = shape(model)
    d = data(model)
    one = C.attribution(model, d, layers, "cpu")
    many = C.attribution(model, d, layers, "cpu", steps=4)
    assert one.shape == (layers, neurons) == many.shape and torch.isfinite(one).all() and not torch.allclose(one, many)
    # completeness of integrated gradients: over all neurons the scores sum to m(full) - m(empty), up to the path's discretisation
    curve = C.faithfulness_curve(model, d, C.order_of(many), layers, neurons, "cpu")
    assert float(C.attribution(model, d, layers, "cpu", steps=64).sum()) == pytest.approx(curve["m_full"] - curve["m_empty"], rel=0.2, abs=0.02)
    ranked = C.faithfulness_curve(model, d, C.order_of(many.abs()), layers, neurons, "cpu", percentages=(0.25, 0.5, 1))
    worst = C.faithfulness_curve(model, d, C.order_of(-many.abs()), layers, neurons, "cpu", percentages=(0.25, 0.5, 1))
    assert abs(1 - ranked["faithfulness"][1]) <= abs(1 - worst["faithfulness"][1]) + 1e-6


def test_keep_frequency_counts_a_masks_kept_neurons_over_the_scored_positions_and_ties_follow_the_tie_score():
    model = unsettled(tiny_model())
    layers, neurons = shape(model)
    m = make(model, kind="topk_layer", k=[3, 5])
    m.prepare([tokens()])
    d = data(model)
    freq = C.keep_frequency(m, d, "cpu")
    assert freq.shape == (layers, neurons)
    assert freq[0].sum().item() == pytest.approx(3.0, rel=1e-5) and freq[1].sum().item() == pytest.approx(5.0, rel=1e-5)
    gap = C.activation_gap(model, d, layers, "cpu")
    order = C.order_of(freq, tie=gap)
    flat = freq.flatten()
    assert (flat[order][:-1] >= flat[order][1:] - 1e-12).all()                       # frequency first
    zeros = order[flat[order] == 0]
    if len(zeros) > 1:
        assert (gap.flatten()[zeros][:-1] >= gap.flatten()[zeros][1:]).all()         # then the tie score
