"""The cross-layer transcoder: one encoder per layer, each latent writing to its own and later layers."""

import copy
import math

import pytest
import torch

from lsae.config import CLTSection
from lsae.trainables.base import Batch
from lsae.trainables.clt import CrossLayerTranscoder

L, D, N_LATENTS, N_TOKENS = 3, 8, 16, 40

BASE = {
    "kind": "clt", "n_latents": N_LATENTS, "cross_layer": True, "bias": False,
    "activation": {"kind": "jumprelu", "bandwidth": 1.0, "initial_threshold": 0.03},
    "normalise": {"kind": "mean_norm_sqrt_d", "batches": 1},
    "aux": None, "tanh_scale": None, "dead_tokens": 1000,
}


def make(seed=0, **overrides):
    section = copy.deepcopy(BASE)
    section.update(overrides)
    torch.manual_seed(seed)
    return CrossLayerTranscoder(CLTSection.model_validate(section), n_layers=L, d_in=D, d_out=D)


def batch(seed=1, n=N_TOKENS):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, L, D, generator=g) * torch.tensor([1.0, 3.0, 0.5])[None, :, None]
    y = torch.randn(n, L, D, generator=g) * torch.tensor([2.0, 0.3, 1.0])[None, :, None]
    return Batch(x_in=x, x_tgt=y)


def fitted(**overrides):
    m = make(**overrides)
    m.fit_scales([batch()])
    return m


# ------------------------------------------------------------------ structure


def test_a_latent_writes_to_its_own_layer_and_the_later_ones_only():
    m = fitted()
    assert [tuple(w.shape) for w in m.W_dec] == [(N_LATENTS, 3, D), (N_LATENTS, 2, D), (N_LATENTS, 1, D)]
    b = batch()
    before, _ = m.reconstruct(b.x_in)
    with torch.no_grad():
        m.W_enc[1] += 1.0                      # change what layer 1's latents see
    after, _ = m.reconstruct(b.x_in)
    assert torch.equal(before[:, 0], after[:, 0])                  # layer 0's output cannot depend on layer 1's latents
    assert not torch.allclose(before[:, 1], after[:, 1]) and not torch.allclose(before[:, 2], after[:, 2])


def test_per_layer_transcoders_are_the_same_model_without_the_cross_layer_decoders():
    m = fitted(cross_layer=False)
    assert [tuple(w.shape) for w in m.W_dec] == [(N_LATENTS, 1, D)] * 3
    b = batch()
    before, _ = m.reconstruct(b.x_in)
    with torch.no_grad():
        m.W_enc[1] += 1.0
    after, _ = m.reconstruct(b.x_in)
    assert torch.equal(before[:, 0], after[:, 0]) and torch.equal(before[:, 2], after[:, 2])
    assert not torch.allclose(before[:, 1], after[:, 1])


def test_there_are_no_biases_unless_asked_for():
    assert {name for name, _ in make().named_parameters()} == {"W_enc", "threshold", "W_dec.0", "W_dec.1", "W_dec.2"}
    assert {"b_enc", "b_dec"} <= {name for name, _ in make(bias=True).named_parameters()}


def test_inputs_and_targets_are_scaled_layer_by_layer_to_a_mean_norm_of_root_d():
    m = fitted()
    b = batch()
    assert m.in_scale.shape == (L,) and m.out_scale.shape == (L,)
    assert torch.allclose((b.x_in / m.in_scale[None, :, None]).norm(dim=-1).mean(0), torch.full((L,), math.sqrt(D)), rtol=1e-5)
    assert torch.allclose((b.x_tgt / m.out_scale[None, :, None]).norm(dim=-1).mean(0), torch.full((L,), math.sqrt(D)), rtol=1e-5)


# ------------------------------------------------------------------ loss and counts


def test_the_loss_is_the_squared_error_summed_over_layers_and_averaged_over_tokens():
    m = fitted()
    b = batch()
    out = m.training_step(b)
    y_hat, _ = m.reconstruct(b.x_in)
    scale = m.out_scale[None, :, None]
    by_hand = ((y_hat - b.x_tgt) / scale).pow(2).sum((1, 2)).mean()
    assert out.task_loss.item() == pytest.approx(by_hand.item(), rel=1e-5)
    assert set(out.metrics) >= {"fvu", "l0", "fvu_l0", "fvu_l2", "l0_l0", "l0_l2"}
    assert out.metrics["fvu"] == pytest.approx(sum(out.metrics[f"fvu_l{i}"] for i in range(L)) / L, rel=1e-5)


def test_counts_are_reported_in_total_and_by_layer_and_reach_the_thresholds():
    m = fitted()
    out = m.training_step(batch())
    total, per_layer = out.counts["l0"], [out.counts[f"l0_l{i}"] for i in range(L)]
    assert total.hard.shape == (N_TOKENS,)
    assert torch.equal(total.hard, sum(c.hard for c in per_layer))
    assert out.metrics["l0"] == pytest.approx(total.hard.mean().item())
    per_layer[1].ste.mean().backward()
    assert m.threshold.grad[1].abs().sum() > 0 and m.threshold.grad[0].abs().sum() == 0   # a layer's count moves only its own thresholds


# ------------------------------------------------------------------ top-k activations


def scores(m, b):
    x = b.x_in / m.in_scale[None, :, None]
    z = torch.einsum("nld,lmd->nlm", x, m.W_enc)
    norms = torch.stack([w.flatten(1).norm(dim=1) for w in m.W_dec])            # [layers, latents]
    return torch.relu(z) * norms, z


def test_cross_layer_top_k_keeps_the_k_best_scores_of_a_token_over_all_layers():
    m = fitted(activation={"kind": "cross_layer_topk", "k": 6, "warmup_from": None, "warmup_steps": 0})
    b = batch()
    _, acts = m.reconstruct(b.x_in)
    assert ((acts != 0).sum((1, 2)) == 6).all()
    score, z = scores(m, b)
    chosen = score.flatten(1).topk(6).indices
    expected = torch.zeros_like(score.flatten(1)).scatter(1, chosen, torch.relu(z).flatten(1).gather(1, chosen))
    assert torch.allclose(acts.flatten(1), expected, atol=1e-6)                   # rectified pre-activations, ranked by score
    assert (acts != 0).sum(2).float().std(0).sum() > 0                            # the split over layers varies by token


def test_per_layer_top_k_keeps_k_in_every_layer():
    m = fitted(activation={"kind": "layer_topk", "k": 2, "warmup_from": None, "warmup_steps": 0})
    _, acts = m.reconstruct(batch().x_in)
    assert ((acts != 0).sum(2) == 2).all()
    out = m.training_step(batch())
    assert out.metrics["l0"] == pytest.approx(6.0) and out.metrics["l0_l1"] == pytest.approx(2.0)


def test_the_budget_of_a_top_k_can_start_high_and_come_down_linearly():
    m = fitted(activation={"kind": "cross_layer_topk", "k": 6, "warmup_from": 12, "warmup_steps": 10})
    assert m.training_step(batch()).metrics["l0"] == pytest.approx(12.0)
    for _ in range(5):
        m.after_optimizer_step()
    assert m.training_step(batch()).metrics["l0"] == pytest.approx(9.0)
    for _ in range(20):
        m.after_optimizer_step()
    assert m.training_step(batch()).metrics["l0"] == pytest.approx(6.0)
    assert ((m.reconstruct(batch().x_in)[1] != 0).sum((1, 2)) == 6).all()          # inference always uses the final budget


# ------------------------------------------------------------------ dead latents


def test_the_pooled_auxiliary_loss_makes_dead_latents_explain_the_error_that_is_left():
    aux = {"kind": "auxk", "k": 4, "coefficient": 1 / 32, "dead_tokens": 100}
    m = fitted(activation={"kind": "cross_layer_topk", "k": 6, "warmup_from": None, "warmup_steps": 0}, aux=aux)
    b = batch()
    assert m.training_step(b).aux_loss.item() == 0.0                               # nothing is dead yet
    for _ in range(3):                                                             # 120 tokens without firing
        m.training_step(b)
    dead = m.tokens_since_fired >= 100
    assert dead.any() and not dead.all()
    out = m.training_step(b)
    assert out.aux_loss.item() > 0
    # by hand: among dead latents, the 4 best scores of each token; their pre-activations decode the error
    score, z = scores(m, b)
    restricted = score.masked_fill(~dead[None], float("-inf")).flatten(1)
    chosen = restricted.topk(4).indices
    aux_acts = torch.zeros_like(restricted).scatter(1, chosen, z.flatten(1).gather(1, chosen)).view_as(z)
    y_hat, _ = m.reconstruct(b.x_in)
    error = (b.x_tgt - y_hat) / m.out_scale[None, :, None]
    e_hat = m.decode(aux_acts)
    assert out.aux_loss.item() == pytest.approx(((error - e_hat).pow(2).sum((1, 2)).mean() / 32).item(), rel=1e-4)
    out.aux_loss.backward()
    assert m.W_enc.grad[dead].abs().sum() > 0 and m.W_enc.grad[~dead].abs().sum() == 0


def test_the_pre_activation_loss_pulls_pre_activations_up_towards_their_thresholds():
    m = fitted(aux={"kind": "preact", "coefficient": 3e-6})
    with torch.no_grad():
        m.threshold.fill_(0.5)
    b = batch()
    out = m.training_step(b)
    score, z = scores(m, b)
    norms = torch.stack([w.flatten(1).norm(dim=1) for w in m.W_dec])
    by_hand = 3e-6 * (torch.relu(0.5 - z) * norms).sum((1, 2)).mean()
    assert out.aux_loss.item() == pytest.approx(by_hand.item(), rel=1e-5)


def test_dead_fraction_counts_latents_that_have_not_fired_for_long_enough():
    m = fitted(activation={"kind": "cross_layer_topk", "k": 2, "warmup_from": None, "warmup_steps": 0}, dead_tokens=100)
    for _ in range(4):
        m.training_step(batch())
    stats = m.pop_window_stats()
    assert 0 < stats["dead_frac"] < 1


# ------------------------------------------------------------------ the tanh measures (T5)


def test_the_tanh_measures_weigh_activations_by_decoder_norms_joined_or_layer_by_layer():
    m = fitted(tanh_scale=4.0)
    b = batch()
    out = m.training_step(b)
    _, acts = m.reconstruct(b.x_in)
    joined = torch.stack([w.flatten(1).norm(dim=1) for w in m.W_dec])              # norm of the concatenated decoder
    separate = torch.stack([w.norm(dim=2).sum(1) for w in m.W_dec])               # a norm per target layer, summed
    assert torch.allclose(out.counts["tanh_joined"].hard, torch.tanh(4.0 * acts * joined).sum((1, 2)), rtol=1e-5)
    assert torch.allclose(out.counts["tanh_separate"].hard, torch.tanh(4.0 * acts * separate).sum((1, 2)), rtol=1e-5)
    out.counts["tanh_joined"].ste.mean().backward()
    assert m.W_dec[0].grad.abs().sum() > 0                                         # the penalty reaches the decoder
    assert "tanh_joined" not in fitted().training_step(b).counts


def test_the_clt_refuses_to_run_before_its_scales_are_fitted():
    with pytest.raises(RuntimeError, match="fit_scales"):
        make().training_step(batch())
