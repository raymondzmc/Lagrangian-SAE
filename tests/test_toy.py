"""T5's toy model: a hand-built two-layer residual MLP computing (a XOR b) AND (c XOR d)."""

import copy

import pytest
import torch

from lsae.config import CLTSection
from lsae.evaluation.toy import evaluate_toy
from lsae.toy import ToyModel
from lsae.trainables.clt import CrossLayerTranscoder


def test_the_toy_model_computes_xor_then_and_on_all_sixteen_inputs():
    toy = ToyModel()
    x = toy.inputs()
    assert x.shape == (16, 4) and set(x.unique().tolist()) == {-1.0, 1.0}
    a, b, c, d = x.T
    expected = ((a != b) & (c != d)).float()
    assert torch.equal(toy.output(x), expected) and expected.sum() == 4


def test_each_value_has_its_own_direction_in_the_residual_stream():
    toy = ToyModel()
    x = toy.inputs()
    batch = toy.batch()
    assert batch.x_in.shape == (16, 2, 9) and batch.x_tgt.shape == (16, 2, 9)
    a, b, c, d = x.T
    e, f, g, h = torch.relu(a - b - 1), torch.relu(b - a - 1), torch.relu(c - d - 1), torch.relu(d - c - 1)
    assert torch.equal(batch.x_in[:, 0, :4], x) and batch.x_in[:, 0, 4:].abs().sum() == 0     # layer 0 reads the inputs
    assert torch.equal(batch.x_tgt[:, 0, 4:8], torch.stack([e, f, g, h], dim=1))               # and writes e, f, g, h
    assert torch.equal(batch.x_in[:, 1], batch.x_in[:, 0] + batch.x_tgt[:, 0])                 # layer 1 reads the stream
    assert torch.equal(batch.x_tgt[:, 1, 8], toy.output(x)) and batch.x_tgt[:, 1, :8].abs().sum() == 0


def test_ablating_the_real_second_layer_leaves_three_quarters_right():
    assert ToyModel().ablated_accuracy() == 0.75


# ------------------------------------------------------------------ hand-built transcoders, to test the evaluation


SECTION = {"kind": "clt", "n_latents": 8, "cross_layer": True, "bias": True,
           "activation": {"kind": "jumprelu", "bandwidth": 1.0, "initial_threshold": 0.5},
           "normalise": {"kind": "none", "batches": 0}, "aux": None, "tanh_scale": 4.0, "dead_tokens": 1000}


def blank(cross_layer=True):
    section = copy.deepcopy(SECTION)
    section["cross_layer"] = cross_layer
    m = CrossLayerTranscoder(CLTSection.model_validate(section), n_layers=2, d_in=9, d_out=9)
    m.fit_scales([])
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        m.threshold.fill_(0.5)
    return m


def faithful():
    """Layer 0 has one latent per XOR neuron; layer 1 has one latent that reads them and computes the AND."""
    m = blank()
    with torch.no_grad():
        for latent, (plus, minus, out) in enumerate(((0, 1, 4), (1, 0, 5), (2, 3, 6), (3, 2, 7))):
            m.W_enc[0, latent, plus], m.W_enc[0, latent, minus] = 1.0, -1.0
            m.b_enc[0, latent] = -1.0
            m.W_dec[0][latent, 0, out] = 1.0                 # to layer 0's output only
        m.W_enc[1, 0, 4:8] = 1.0
        m.b_enc[1, 0] = -1.0
        m.W_dec[1][0, 0, 8] = 1.0
    return m


def shortcut():
    """Layer 0 has one latent per true case, writing the answer straight to layer 1's output; layer 1 is silent."""
    m = faithful()
    with torch.no_grad():
        m.W_enc[1].zero_()
        m.b_enc[1].zero_()
        m.W_dec[1].zero_()
        cases = [(1, -1, 1, -1), (1, -1, -1, 1), (-1, 1, 1, -1), (-1, 1, -1, 1)]
        for latent, case in enumerate(cases, start=4):
            m.W_enc[0, latent, :4] = torch.tensor(case, dtype=torch.float32)
            m.b_enc[0, latent] = -3.0                         # fires (at 1) on exactly one input
            m.W_dec[0][latent, 1, 8] = 1.0                    # layer 0 latent -> layer 1 output
    return m


def test_a_faithful_transcoder_passes_every_check():
    result = evaluate_toy(ToyModel(), faithful())
    assert result["replacement_accuracy"] == 1.0
    assert result["l0_per_layer"] == pytest.approx([1.0, 0.25])
    assert result["mse_per_layer"] == pytest.approx([0.0, 0.0], abs=1e-9)
    assert result["ablated_accuracy"] == 0.75 and result["ablation_matches_model"]
    assert result["layer1_share_of_output"] == pytest.approx(1.0)
    (feature,) = result["layer1_features"]
    assert feature["fires_on"] == 4 and feature["matches_and"] and feature["reads_intermediates"] == pytest.approx(1.0)
    assert result["layer1_faithful"]


def test_a_shortcut_transcoder_is_fully_accurate_and_caught_by_the_ablation():
    result = evaluate_toy(ToyModel(), shortcut())
    assert result["replacement_accuracy"] == 1.0
    assert result["l0_per_layer"][1] == 0.0
    assert result["ablated_accuracy"] == 1.0 and not result["ablation_matches_model"]
    assert result["layer1_share_of_output"] == pytest.approx(0.0)
    assert result["layer1_features"] == [] and not result["layer1_faithful"]


def test_active_but_idle_second_layer_latents_are_reported_as_spurious():
    m = shortcut()
    with torch.no_grad():                                   # a layer-1 latent that fires on every input and writes nothing
        m.b_enc[1, 3] = 2.0
    result = evaluate_toy(ToyModel(), m)
    assert result["l0_per_layer"][1] == 1.0
    assert result["ablated_accuracy"] == 1.0 and not result["layer1_faithful"]
    (feature,) = result["layer1_features"]
    assert feature["fires_on"] == 16 and not feature["matches_and"]
