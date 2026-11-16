"""The dictionary: one encoder, one decoder, a choice of activation.

It is an SAE when it predicts its own input and a transcoder when the target is
another site.
"""

import copy
import math

import pytest
import torch

from lsae.config import DictionarySection
from lsae.trainables.base import Batch
from lsae.trainables.dictionary import Dictionary

from conftest import BASE_CONFIG

D, N_LATENTS = 16, 64


def make(d_in=D, d_out=D, seed=0, **overrides):
    section = copy.deepcopy(BASE_CONFIG["trainable"])
    for key, value in overrides.items():
        section[key] = value
    torch.manual_seed(seed)
    return Dictionary(DictionarySection.model_validate(section), d_in=d_in, d_out=d_out)


def batch(n_tokens=200, d=D, seed=1, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    x = scale * torch.randn(n_tokens, d, generator=g)
    return Batch(x_in=x, x_tgt=x)


# ------------------------------------------------------------------- set-up


def test_decoder_rows_start_at_unit_norm_and_the_encoder_is_tied():
    m = make()
    assert torch.allclose(m.W_dec.norm(dim=1), torch.ones(N_LATENTS), atol=1e-6)
    assert torch.equal(m.W_enc.data, m.W_dec.data)
    assert torch.count_nonzero(m.b_enc) == 0 and torch.count_nonzero(m.b_dec) == 0
    assert torch.allclose(m.threshold, torch.full((N_LATENTS,), 0.001))


def test_unit_mean_sq_scale_gives_unit_mean_squared_norm():
    m = make()
    batches = [batch(seed=s) for s in range(3)]
    m.fit_scales(batches)
    x = torch.cat([b.x_in for b in batches])
    assert ((x / m.in_scale) ** 2).sum(-1).mean().item() == pytest.approx(1.0, rel=1e-5)
    assert m.out_scale.item() == pytest.approx(m.in_scale.item())


def offset_batch(seed):
    b = batch(seed=seed)
    shifted = b.x_in + torch.arange(D, dtype=torch.float32)   # activations with a large mean, as in a residual stream
    return Batch(x_in=shifted, x_tgt=shifted)


def test_the_decoder_bias_starts_at_zero_unless_asked_to_start_at_the_data_mean():
    batches = [offset_batch(s) for s in range(3)]
    plain = make()
    plain.fit_scales(batches)
    assert torch.count_nonzero(plain.b_dec) == 0

    centred = make(bias_init="mean")
    centred.fit_scales(batches)
    target = torch.cat([b.x_tgt for b in batches]) / centred.out_scale
    assert torch.allclose(centred.b_dec, target.mean(0), atol=1e-5)
    # with the pre-encoder bias the encoder then sees centred inputs
    assert centred._pre(batches[0].x_in).mean().abs() < plain._pre(batches[0].x_in).mean().abs()


def test_a_bias_at_the_mean_lets_far_more_latents_fire_at_initialisation():
    batches = [offset_batch(s) for s in range(3)]
    fired = {}
    for init in ("zeros", "mean"):
        m = make(bias_init=init, activation={"kind": "topk", "k": 4}, calibration=None)
        m.fit_scales(batches)
        _, acts = m.reconstruct(torch.cat([b.x_in for b in batches]))
        fired[init] = int((acts != 0).any(0).sum())
    assert fired["mean"] > 1.5 * fired["zeros"]


def test_mean_norm_scale_gives_mean_norm_sqrt_d():
    m = make(normalise={"kind": "mean_norm_sqrt_d", "batches": 2})
    batches = [batch(seed=s) for s in range(2)]
    m.fit_scales(batches)
    x = torch.cat([b.x_in for b in batches])
    assert (x / m.in_scale).norm(dim=-1).mean().item() == pytest.approx(math.sqrt(D), rel=1e-5)


def test_training_before_the_scales_are_fitted_is_refused():
    m = make()
    with pytest.raises(RuntimeError, match="fit_scales"):
        m.training_step(batch())


def test_calibration_sets_each_latent_to_fire_on_its_share_of_tokens():
    m = make()
    b = batch(n_tokens=640)
    m.fit_scales([b])
    m.calibrate([b])
    # target 4 of 64 latents over 640 tokens: every latent fires on exactly 40 of them
    out = m.training_step(b)
    fires = (out.acts != 0).sum(0)
    assert fires.tolist() == [40] * N_LATENTS
    assert out.counts["l0"].hard.mean().item() == pytest.approx(4.0)
    assert (m.threshold >= 1e-4).all()


def test_calibration_over_several_batches_matches_one_pass_over_their_union():
    b1, b2 = batch(n_tokens=320, seed=1), batch(n_tokens=320, seed=2)
    union = Batch(x_in=torch.cat([b1.x_in, b2.x_in]), x_tgt=torch.cat([b1.x_tgt, b2.x_tgt]))
    m1, m2 = make(), make()
    for m in (m1, m2):
        m.fit_scales([union])
    m1.calibrate([b1, b2])
    m2.calibrate([union])
    assert torch.allclose(m1.threshold, m2.threshold)


# ---------------------------------------------------------------- activations


def test_jumprelu_counts_are_the_number_of_nonzero_activations():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    out = m.training_step(b)
    nonzero = (out.acts != 0).sum(-1).float()
    assert torch.equal(out.counts["l0"].hard, nonzero)
    assert torch.equal(out.counts["l0"].ste.detach(), nonzero)


def test_the_count_sends_gradient_to_thresholds_only():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    out = m.training_step(b)
    out.counts["l0"].ste.sum().backward()
    assert m.threshold.grad is not None and torch.count_nonzero(m.threshold.grad) > 0
    assert m.W_enc.grad is None or torch.count_nonzero(m.W_enc.grad) == 0
    assert not out.counts["l0"].hard.requires_grad


def test_topk_keeps_exactly_k_latents_per_token():
    m = make(activation={"kind": "topk", "k": 5}, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    assert out.counts["l0"].hard.tolist() == [5.0] * 200
    _, acts = m.reconstruct(b.x_in)
    assert ((acts != 0).sum(-1) == 5).all()


def test_batchtopk_keeps_k_per_token_on_average_while_training():
    m = make(activation={"kind": "batchtopk", "k": 5, "threshold_momentum": 0.9, "threshold_start_step": 0},
             calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    per_token = out.counts["l0"].hard
    assert per_token.mean().item() == pytest.approx(5.0)
    assert per_token.min() < per_token.max()  # the budget is shared across the batch


def test_batchtopk_uses_its_running_threshold_at_inference():
    m = make(activation={"kind": "batchtopk", "k": 5, "threshold_momentum": 0.0, "threshold_start_step": 0},
             calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    smallest_kept = out.acts[out.acts > 0].min().item()
    assert m.inference_threshold.item() == pytest.approx(smallest_kept)
    _, acts = m.reconstruct(b.x_in)
    # same batch: everything strictly above the threshold, i.e. all but the activation that set it
    assert torch.equal(acts != 0, out.acts > smallest_kept)
    assert int((acts != 0).sum()) == int((out.acts != 0).sum()) - 1


def test_batchtopk_refuses_inference_before_its_threshold_has_been_set():
    m = make(activation={"kind": "batchtopk", "k": 5, "threshold_momentum": 0.9, "threshold_start_step": 10},
             calibration=None)
    b = batch()
    m.fit_scales([b])
    m.training_step(b)  # step 0 of a run whose threshold only starts at step 10
    with pytest.raises(RuntimeError, match="threshold_start_step"):
        m.reconstruct(b.x_in)  # with no threshold every positive pre-activation would pass


# ---------------------------------------------------------------------- loss


def _losses(recon):
    m = make(recon=recon)
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    return m, m.training_step(b).task_loss.item()


def test_raw_space_loss_is_the_per_element_mse_of_the_unscaled_reconstruction():
    m, loss = _losses({"space": "raw", "reduction": "mean"})
    b = batch()
    y_hat, _ = m.reconstruct(b.x_in)
    assert loss == pytest.approx(torch.nn.functional.mse_loss(y_hat, b.x_tgt).item(), rel=1e-5)


def test_loss_space_and_reduction_differ_by_known_factors():
    m, raw_mean = _losses({"space": "raw", "reduction": "mean"})
    _, norm_mean = _losses({"space": "normalised", "reduction": "mean"})
    _, norm_sum = _losses({"space": "normalised", "reduction": "sum"})
    assert raw_mean == pytest.approx(norm_mean * m.out_scale.item() ** 2, rel=1e-5)
    assert norm_sum == pytest.approx(norm_mean * D, rel=1e-5)


def test_reconstruct_returns_the_reconstruction_in_raw_units():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    y_hat, acts = m.reconstruct(b.x_in)
    assert torch.allclose(y_hat, (acts @ m.W_dec + m.b_dec) * m.out_scale, atol=1e-6)


# ----------------------------------------------------------- decoder and thresholds


def test_the_decoder_gradient_loses_its_component_along_each_row():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    m.training_step(b).task_loss.backward()
    along = (m.W_dec.grad * m.W_dec.data).sum(dim=1)
    assert torch.allclose(along, torch.zeros(N_LATENTS), atol=1e-6)


def test_after_a_step_rows_are_unit_norm_and_thresholds_are_not_negative():
    m = make()
    with torch.no_grad():
        m.W_dec.mul_(3.0)
        m.threshold[:5] = -0.2
    m.after_optimizer_step()
    assert torch.allclose(m.W_dec.norm(dim=1), torch.ones(N_LATENTS), atol=1e-6)
    assert (m.threshold >= 0).all()


# ----------------------------------------------------------------- dead latents


def test_no_auxiliary_loss_while_no_latent_is_dead():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    out = m.training_step(b)
    assert out.aux_loss.item() == 0.0
    assert (m.tokens_since_fired <= 200).all()


def test_auxiliary_loss_matches_the_published_form_on_dead_latents():
    # dictionary_learning/trainers/top_k.py get_auxiliary_loss, after OpenAI's normalized_mse:
    # ||e - e_hat||^2 summed over dims, mean over tokens, divided by the residual's variance.
    m = make(aux={"k": 3, "coefficient": 0.5, "dead_tokens": 1000})
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    with torch.no_grad():
        m.threshold[:10] = 1e6  # ten latents that cannot fire
        m.tokens_since_fired[:10] = 5000
    out = m.training_step(b)

    with torch.no_grad():
        x = b.x_in / m.in_scale
        z = (x - m.b_dec) @ m.W_enc.T + m.b_enc
        y_hat = out.acts @ m.W_dec + m.b_dec
        e = x - y_hat
        dead_z = torch.relu(z[:, :10])
        vals, idx = dead_z.topk(3, dim=-1)
        e_hat = torch.zeros_like(dead_z).scatter_(-1, idx, vals) @ m.W_dec[:10]
        num = (e - e_hat).pow(2).sum(-1).mean()
        den = (e - e.mean(0)).pow(2).sum(-1).mean()
    assert out.aux_loss.item() == pytest.approx(0.5 * (num / den).item(), rel=1e-5)
    assert out.aux_loss.requires_grad


def test_the_dead_counter_resets_for_latents_that_fire():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    with torch.no_grad():
        m.tokens_since_fired.fill_(777)
    out = m.training_step(b)
    fired = (out.acts != 0).any(0)
    assert (m.tokens_since_fired[fired] == 0).all()
    assert (m.tokens_since_fired[~fired] == 777 + 200).all()


def test_window_stats_report_dead_and_dense_fractions_then_reset():
    m = make(aux={"k": 3, "coefficient": 0.5, "dead_tokens": 1000})
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    with torch.no_grad():
        m.threshold[:16] = 1e6       # 16 of 64 never fire
        m.threshold[16:24] = -1e6    # 8 of 64 fire on every token
        m.tokens_since_fired[:16] = 5000
    m.training_step(b)
    stats = m.pop_window_stats()
    assert stats["dead_frac"] == pytest.approx(16 / 64)
    assert stats["dense_frac"] == pytest.approx(8 / 64)  # more than 10% of tokens
    assert m.pop_window_stats()["dense_frac"] == 0.0


# ------------------------------------------------------------------ transcoder


def test_a_transcoder_reads_one_width_and_predicts_another():
    m = make(d_in=16, d_out=24, pre_bias=False, tied_init=False)
    g = torch.Generator().manual_seed(0)
    b = Batch(x_in=torch.randn(100, 16, generator=g), x_tgt=torch.randn(100, 24, generator=g))
    m.fit_scales([b])
    m.calibrate([b])
    out = m.training_step(b)
    y_hat, _ = m.reconstruct(b.x_in)
    assert y_hat.shape == (100, 24) and torch.isfinite(out.task_loss)
    assert m.in_scale.item() != pytest.approx(m.out_scale.item())


def test_pre_bias_and_tied_init_need_matching_widths():
    with pytest.raises(ValueError, match="pre_bias"):
        make(d_in=16, d_out=24, tied_init=False)
    with pytest.raises(ValueError, match="tied_init"):
        make(d_in=16, d_out=24, pre_bias=False)


def test_state_round_trips_including_scales_and_counters():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    m.training_step(b)
    clone = make(seed=5)
    clone.load_state_dict(m.state_dict())
    y1, a1 = m.reconstruct(b.x_in)
    y2, a2 = clone.reconstruct(b.x_in)
    assert torch.equal(y1, y2) and torch.equal(a1, a2)
    assert torch.equal(clone.tokens_since_fired, m.tokens_since_fired)


# ------------------------------------------------------- variants tried in the small-scale screen

JUMP = {"kind": "jumprelu", "bandwidth": 0.01, "initial_threshold": 0.001}


def test_with_the_pre_gradient_the_count_also_reaches_the_encoder():
    m = make(activation={**JUMP, "bandwidth": 0.5, "pre_gradient": True}, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    out.counts["l0"].ste.sum().backward()
    assert torch.count_nonzero(m.W_enc.grad) > 0 and torch.count_nonzero(m.threshold.grad) > 0


WARM = {**JUMP, "warm_start": {"k": 5, "steps": 2, "threshold_momentum": 0.0}}


def test_a_warm_start_selects_like_batchtopk_and_leaves_the_thresholds_alone():
    m = make(activation=WARM, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    assert out.counts["l0"].hard.mean().item() == pytest.approx(5.0)
    assert out.counts["l0"].hard.min() < out.counts["l0"].hard.max()
    assert not out.counts["l0"].ste.requires_grad
    (out.task_loss + out.counts["l0"].ste.sum()).backward()
    assert m.threshold.grad is None or torch.count_nonzero(m.threshold.grad) == 0
    assert torch.allclose(m.threshold, torch.full((N_LATENTS,), 0.001))
    assert m.inference_threshold.item() == pytest.approx(out.acts[out.acts > 0].min().item())


def test_after_the_warm_start_every_threshold_is_the_running_one_and_the_gate_is_jumprelu():
    m = make(activation=WARM, calibration=None)
    b = batch()
    m.fit_scales([b])
    for _ in range(2):
        out = m.training_step(b)
        m.after_optimizer_step()
    running = out.acts[out.acts > 0].min().item()
    assert torch.allclose(m.threshold, torch.full((N_LATENTS,), running))
    out = m.training_step(b)
    assert out.counts["l0"].ste.requires_grad
    assert torch.equal(out.acts != 0, m._pre(b.x_in) > m.threshold)
    # same batch, thresholds at the smallest kept value: everything it kept but the value that set it
    assert int((out.acts != 0).sum()) == 5 * 200 - 1
    _, acts = m.reconstruct(b.x_in)
    assert torch.equal(acts, out.acts)


def test_during_the_warm_start_inference_uses_the_running_threshold():
    m = make(activation=WARM, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    _, acts = m.reconstruct(b.x_in)
    assert torch.equal(acts != 0, out.acts > m.inference_threshold)


def test_a_warm_start_and_calibration_are_not_combined():
    with pytest.raises(ValueError, match="warm"):
        make(activation=WARM)   # the base section calibrates


HARD_CONCRETE = {"kind": "hard_concrete", "temperature": 0.05, "beta": 2 / 3, "stretch": [-0.1, 1.1],
                 "initial_threshold": 0.3}


def test_hard_concrete_gates_are_between_zero_and_one_and_random_while_training():
    m = make(activation=HARD_CONCRETE, calibration=None)
    b = batch()
    m.fit_scales([b])
    first, second = m.training_step(b).acts, m.training_step(b).acts
    z = torch.relu(m._pre(b.x_in))
    assert not torch.equal(first, second)
    assert (first >= 0).all() and (first <= z + 1e-6).all()
    assert ((first == 0) & (z > 0)).any() and ((first == z) & (z > 0)).any()   # gates reach exactly 0 and exactly 1


def test_hard_concrete_inference_is_the_deterministic_gate():
    m = make(activation=HARD_CONCRETE, calibration=None)
    b = batch()
    m.fit_scales([b])
    _, acts = m.reconstruct(b.x_in)
    _, again = m.reconstruct(b.x_in)
    z = m._pre(b.x_in)
    gate = (torch.sigmoid((z - m.threshold) / 0.05) * 1.2 - 0.1).clamp(0, 1)
    assert torch.equal(acts, again)
    assert torch.allclose(acts, torch.relu(z) * gate, atol=1e-6)


def test_the_hard_concrete_count_is_the_expected_number_of_open_gates_and_reaches_encoder_and_thresholds():
    m = make(activation=HARD_CONCRETE, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    z = m._pre(b.x_in).detach()
    logit = (z - m.threshold.detach()) / 0.05
    expected = torch.sigmoid(logit - (2 / 3) * math.log(0.1 / 1.1)).sum(-1)
    assert torch.allclose(out.counts["l0"].ste.detach(), expected, rtol=1e-5)
    # the controller sees what inference would count
    _, acts = m.reconstruct(b.x_in)
    assert torch.equal(out.counts["l0"].hard, (acts != 0).sum(-1).float())
    out.counts["l0"].ste.sum().backward()
    assert torch.count_nonzero(m.threshold.grad) > 0 and torch.count_nonzero(m.W_enc.grad) > 0


def test_the_sampled_open_share_matches_the_expected_count():
    m = make(activation=HARD_CONCRETE, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    torch.manual_seed(0)
    with torch.no_grad():
        m.b_enc.fill_(1.0)   # keep pre-activations positive, so a gate that opens shows as a nonzero activation
        m.threshold.fill_(1.0)   # and the thresholds in the middle of them, so gates are neither all open nor all shut
    outs = [m.training_step(b) for _ in range(20)]
    sampled = torch.stack([(o.acts != 0).sum(-1).float() for o in outs]).mean()
    assert sampled.item() == pytest.approx(outs[0].counts["l0"].ste.mean().item(), rel=0.02)


@pytest.mark.parametrize("surrogate", ["l1", "tanh"])
def test_a_relu_dictionary_counts_positive_latents_and_penalises_a_surrogate(surrogate):
    m = make(activation={"kind": "relu", "surrogate": surrogate, "tanh_scale": 4.0}, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    acts = torch.relu(m._pre(b.x_in))
    assert torch.equal(out.acts, acts.detach())
    assert torch.equal(out.counts["l0"].hard, (acts > 0).sum(-1).float())
    want = acts.sum(-1) if surrogate == "l1" else torch.tanh(4.0 * acts).sum(-1)
    assert torch.allclose(out.counts["l0"].ste, want)
    out.counts["l0"].ste.sum().backward()
    assert torch.count_nonzero(m.W_enc.grad) > 0
    _, at_inference = m.reconstruct(b.x_in)
    assert torch.equal(at_inference, acts.detach())


def test_the_dead_share_and_the_unweighted_auxiliary_error_are_reported_as_a_count():
    m = make(aux={"k": 3, "coefficient": 0.5, "dead_tokens": 1000})
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    with torch.no_grad():
        m.threshold[:16] = 1e6  # sixteen of 64 latents that cannot fire
        m.tokens_since_fired[:16] = 5000
    out = m.training_step(b)
    dead = out.counts["dead"]
    assert dead.hard.tolist() == [0.25] and not dead.hard.requires_grad
    assert dead.ste.requires_grad and 0.5 * dead.ste.mean().item() == pytest.approx(out.aux_loss.item(), rel=1e-6)


def test_without_an_auxiliary_loss_there_is_no_dead_count():
    m = make(aux=None)
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    assert "dead" not in m.training_step(b).counts


def test_the_reconstruction_loss_can_be_multiplied_by_a_constant():
    b = batch()
    losses = []
    for recon in ({"space": "normalised", "reduction": "sum"}, {"space": "normalised", "reduction": "sum", "scale": 13.72}):
        m = make(recon=recon)
        m.fit_scales([b])
        m.calibrate([b])
        losses.append(m.training_step(b).task_loss.item())
    assert losses[1] == pytest.approx(13.72 * losses[0], rel=1e-5)


def test_a_running_threshold_that_is_not_finite_stops_the_run():
    m = make(activation={"kind": "batchtopk", "k": 5, "threshold_momentum": 0.9, "threshold_start_step": 0}, calibration=None)
    with pytest.raises(RuntimeError, match="not finite"):
        m._update_inference_threshold(torch.tensor([[float("inf")]]), 0.9, 0)
    assert m.inference_threshold.item() == -1.0   # and the stored threshold is left as it was


def test_the_hard_concrete_count_can_be_kept_from_the_encoder():
    m = make(activation={**HARD_CONCRETE, "penalty_to_encoder": False}, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    out.counts["l0"].ste.sum().backward()
    assert torch.count_nonzero(m.threshold.grad) > 0
    assert m.W_enc.grad is None or torch.count_nonzero(m.W_enc.grad) == 0
    # the reconstruction still reaches the encoder through the gate
    m.zero_grad()
    m.training_step(b).task_loss.backward()
    assert torch.count_nonzero(m.W_enc.grad) > 0


def test_the_batchs_unexplained_variance_is_reported_as_a_count_without_a_graph():
    m = make()
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    out = m.training_step(b)
    fvu = out.counts["fvu"]
    assert fvu.hard.shape == (1,) and fvu.hard.item() == pytest.approx(out.metrics["fvu"]) and not fvu.hard.requires_grad


GLOBAL = {"kind": "global_threshold", "k": 5, "initial_threshold": 0.05, "step_size": 0.1}


def test_a_global_threshold_keeps_what_exceeds_it_and_is_the_same_gate_at_inference():
    m = make(activation=GLOBAL, calibration=None)
    b = batch()
    m.fit_scales([b])
    z = torch.relu(m._pre(b.x_in))
    _, at_inference = m.reconstruct(b.x_in)
    out = m.training_step(b)
    assert torch.equal(out.acts, (z * (z > 0.05)).detach()) and torch.equal(at_inference, out.acts)
    assert torch.equal(out.counts["l0"].hard, (out.acts != 0).sum(-1).float()) and not out.counts["l0"].ste.requires_grad


def test_the_global_threshold_moves_by_a_factor_set_by_the_clipped_relative_violation():
    m = make(activation=GLOBAL, calibration=None)
    b = batch()
    m.fit_scales([b])
    l0 = m.training_step(b).counts["l0"].hard.mean().item()
    violation = max(-1.0, min(1.0, (l0 - 5) / 5))
    assert violation != 0 and m.global_threshold.item() == pytest.approx(0.05 * math.exp(0.1 * violation), rel=1e-5)
    before = m.global_threshold.item()
    m.reconstruct(b.x_in)
    assert m.global_threshold.item() == before   # inference does not move it


def test_the_global_threshold_gets_no_gradient_and_the_loss_is_reconstruction_only():
    m = make(activation=GLOBAL, calibration=None)
    b = batch()
    m.fit_scales([b])
    m.training_step(b).task_loss.backward()
    assert torch.count_nonzero(m.W_enc.grad) > 0 and not m.global_threshold.requires_grad


# ------------------------------------- the normalised dual step and the hand-over (plan of 2026-11-14, A and B)

NORMALISED = {"kind": "global_threshold", "k": 5, "initial_threshold": 0.05,
              "normalised": {"gain": 1.0, "elasticity_decay": 0.0}}
BATCHTOPK = {"kind": "batchtopk", "k": 5, "threshold_momentum": 0.9, "threshold_start_step": 0}


def exact_cut(m, b, k=5):
    """The smallest activation BatchTopK would keep on this batch."""
    r = torch.relu(m._pre(b.x_in))
    return r.flatten().topk(k * r.shape[0]).values.min().item()


def direct_elasticity(m, b, theta, probe=1.05):
    r = torch.relu(m._pre(b.x_in))
    l0 = lambda t: (r > t).float().sum().item() / r.shape[0]  # noqa: E731
    return (l0(theta / probe) - l0(theta * probe)) / (2 * math.log(probe) * l0(theta))


@pytest.mark.parametrize("off_by", [0.9, 1.1])
def test_one_normalised_step_at_full_gain_lands_within_3_percent_of_the_batchs_exact_cut(off_by):
    m = make(activation=NORMALISED, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    cut = exact_cut(m, b)
    m.global_threshold.fill_(off_by * cut)
    m.training_step(b)
    assert abs(m.global_threshold.item() / cut - 1) < 0.03
    assert abs(off_by - 1) > 0.03   # it started outside the band it lands in


def test_the_normalised_step_is_the_gain_over_the_elasticity_times_the_clipped_log_ratio():
    m = make(activation={**NORMALISED, "normalised": {"gain": 0.2, "elasticity_decay": 0.0}}, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    theta = 0.8 * exact_cut(m, b)   # near the cut, where the elasticity is inside its clamp and the error is not clipped
    m.global_threshold.fill_(theta)
    theta = m.global_threshold.item()
    elasticity = direct_elasticity(m, b, theta)
    l0 = m.training_step(b).counts["l0"].hard.mean().item()
    error = math.log(l0 / 5)
    assert 0.5 < elasticity < 50 and 0 < error < 1
    assert m.global_threshold.item() == pytest.approx(theta * math.exp(0.2 / elasticity * error), rel=1e-5)
    assert m.elasticity.item() == pytest.approx(elasticity, rel=1e-5)
    before = m.global_threshold.item()
    m.reconstruct(b.x_in)
    assert m.global_threshold.item() == before   # inference does not move it


def test_the_elasticity_is_a_running_mean_that_starts_at_its_first_value_and_is_clamped_when_used():
    section = {**NORMALISED, "normalised": {"gain": 0.2, "elasticity_decay": 0.75, "elasticity_clamp": [3.0, 50.0]}}
    m = make(activation=section, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    first = direct_elasticity(m, b, 0.05)
    l0 = m.training_step(b).counts["l0"].hard.mean().item()
    assert m.elasticity.item() == pytest.approx(first, rel=1e-5) and first < 3.0
    # under the clamp's floor, the step is taken as if the elasticity were at the floor
    assert m.global_threshold.item() == pytest.approx(0.05 * math.exp(0.2 / 3.0 * max(-1.0, min(1.0, math.log(l0 / 5)))), rel=1e-5)
    theta = m.global_threshold.item()
    second = direct_elasticity(m, b, theta)
    m.training_step(b)
    assert m.elasticity.item() == pytest.approx(0.75 * first + 0.25 * second, rel=1e-5)


def test_with_nothing_active_the_normalised_step_lowers_the_threshold_and_stays_finite():
    m = make(activation={**NORMALISED, "initial_threshold": 1e6}, calibration=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    assert out.counts["l0"].hard.sum() == 0
    assert m.global_threshold.item() == pytest.approx(1e6 * math.exp(-1.0), rel=1e-5)   # gain 1, elasticity taken as 1
    assert m.elasticity.item() < 0   # still unmeasured


def test_a_global_threshold_has_a_fixed_step_or_a_normalised_one_not_both_or_neither():
    for activation in ({"kind": "global_threshold", "k": 5, "initial_threshold": 0.05},
                       {**NORMALISED, "step_size": 0.1}):
        with pytest.raises(ValueError, match="step"):
            make(activation=activation, calibration=None)


HAND_OVER = {**NORMALISED, "normalised": {"gain": 0.2, "elasticity_decay": 0.5}, "hand_over": {"steps": 3, "decay": 0.5}}


def _train(m, batches):
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-2)
    outs = []
    for b in batches:
        out = m.training_step(b)
        optimizer.zero_grad()
        (out.task_loss + out.aux_loss).backward()
        optimizer.step()
        m.after_optimizer_step()
        outs.append(out)
    return outs


def test_before_the_hand_over_the_run_is_bit_identical_to_batchtopk():
    batches = [batch(seed=s) for s in (1, 2, 3)]
    weights = []
    for activation in (BATCHTOPK, HAND_OVER):
        m = make(activation=activation, calibration=None)
        m.fit_scales(batches[:1])
        outs = _train(m, batches)
        weights.append([outs[-1].acts, outs[-1].task_loss.detach()] + [p.detach().clone() for p in (m.W_enc, m.W_dec, m.b_enc, m.b_dec)])
    for ours, theirs in zip(weights[1], weights[0]):
        assert torch.equal(ours, theirs)


def test_during_the_hand_over_the_threshold_is_the_running_geometric_mean_of_the_batchs_cut():
    m = make(activation=HAND_OVER, calibration=None)
    batches = [batch(seed=s) for s in (1, 2)]
    m.fit_scales(batches[:1])
    cuts = []
    for b in batches:
        cuts.append(exact_cut(m, b))
        _train(m, [b])
    log_mean = 0.5 * math.log(cuts[0]) + 0.5 * math.log(cuts[1])   # the first value is taken as it is
    assert m.global_threshold.item() == pytest.approx(math.exp(log_mean), rel=1e-5)
    assert m.cut_drift.item() == pytest.approx(log_mean - math.log(cuts[0]), rel=1e-3, abs=1e-7)
    _, acts = m.reconstruct(batches[0].x_in)   # inference gates with that threshold throughout
    assert torch.equal(acts != 0, torch.relu(m._pre(batches[0].x_in)) > m.global_threshold)


def test_after_the_hand_over_the_gate_is_the_threshold_and_the_dual_step_moves_it():
    m = make(activation=HAND_OVER, calibration=None)
    batches = [batch(seed=s) for s in (1, 2, 3, 4)]
    m.fit_scales(batches[:1])
    _train(m, batches[:3])
    handed = m.global_threshold.item()
    elasticity = m.elasticity.item()
    assert elasticity > 0   # measured at the cut while BatchTopK was selecting, so the first dual step has one
    r = torch.relu(m._pre(batches[3].x_in))
    out = m.training_step(batches[3])
    assert torch.equal(out.acts != 0, (r > handed).detach())
    l0 = out.counts["l0"].hard.mean().item()
    blended = 0.5 * elasticity + 0.5 * direct_elasticity(m, batches[3], handed)
    expected = handed * math.exp(0.2 / max(0.5, min(50.0, blended)) * max(-1.0, min(1.0, math.log(l0 / 5))))
    assert m.global_threshold.item() == pytest.approx(expected, rel=1e-5)


def test_a_threshold_can_start_at_the_first_batchs_exact_cut():
    m = make(activation={**NORMALISED, "normalised": {"gain": 0.2}, "start_at_first_cut": True}, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    cut = exact_cut(m, b)
    out = m.training_step(b)
    kept = int((out.acts != 0).sum())
    assert kept == 5 * 2000 - 1   # everything BatchTopK would keep but the value that set the cut
    assert abs(m.global_threshold.item() / cut - 1) < 1e-3   # and the first dual step barely moves it
    m.after_optimizer_step()
    m.global_threshold.fill_(2 * cut)
    m.training_step(b)
    assert m.global_threshold.item() < 2 * cut and m.global_threshold.item() > 1.2 * cut   # later steps are dual steps, not resets


def test_a_hand_over_and_a_start_at_the_first_cut_are_not_combined():
    with pytest.raises(ValueError, match="hand"):
        make(activation={**HAND_OVER, "start_at_first_cut": True}, calibration=None)


# ------------------------------------------------------------------ what is logged about the gate


@pytest.mark.parametrize("activation", [BATCHTOPK, NORMALISED, GLOBAL, HAND_OVER, WARM])
def test_on_a_logged_step_the_batchs_cut_and_the_gates_elasticity_are_reported(activation):
    m = make(activation=activation, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    cut = exact_cut(m, b)
    quiet = m.training_step(b).metrics
    assert "cut" not in quiet and "elasticity" not in quiet
    m = make(activation=activation, calibration=None)
    m.fit_scales([b])
    m.diagnose = True
    selecting = activation.get("kind") == "batchtopk" or "hand_over" in activation or "warm_start" in activation
    at = cut if selecting else activation["initial_threshold"]
    metrics = m.training_step(b).metrics
    assert metrics["cut"] == pytest.approx(cut, rel=1e-6)
    assert metrics["elasticity"] == pytest.approx(direct_elasticity(m, b, at), rel=1e-4)


def test_a_jumprelu_gate_reports_its_elasticity_to_a_common_scale_of_its_thresholds():
    m = make(activation={**JUMP, "initial_threshold": 0.3}, calibration=None)
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    m.diagnose = True
    with torch.no_grad():
        m.threshold.mul_(torch.linspace(0.5, 1.5, N_LATENTS))
    z = m._pre(b.x_in)
    l0 = lambda s: (z > s * m.threshold).float().sum().item() / z.shape[0]  # noqa: E731
    metrics = m.training_step(b).metrics
    assert metrics["elasticity"] == pytest.approx((l0(1 / 1.05) - l0(1.05)) / (2 * math.log(1.05) * l0(1.0)), rel=1e-4)
    assert "cut" not in metrics   # the gate is not told a budget


def test_the_hand_over_reports_the_cuts_drift_and_the_count_error_it_predicts():
    m = make(activation=HAND_OVER, calibration=None)
    batches = [batch(seed=s) for s in (1, 2)]
    m.fit_scales(batches[:1])
    _train(m, batches[:1])
    m.diagnose = True
    metrics = m.training_step(batches[1]).metrics
    assert metrics["cut_drift"] == pytest.approx(m.cut_drift.item())
    assert metrics["predicted_l0_error"] == pytest.approx(m.elasticity.item() * abs(m.cut_drift.item()) / 0.2, rel=1e-5)


# --------------------------------------------------------- a common scale on the gate, for inference only


@pytest.mark.parametrize("activation", [BATCHTOPK, GLOBAL, {**JUMP, "initial_threshold": 0.3}])
def test_a_gate_scale_multiplies_the_threshold_at_inference_and_leaves_training_alone(activation):
    m = make(activation=activation, calibration=None)
    b = batch()
    m.fit_scales([b])
    trained = m.training_step(b)
    theta = {"batchtopk": getattr(m, "inference_threshold", None), "global_threshold": getattr(m, "global_threshold", None),
             "jumprelu": getattr(m, "threshold", None)}[activation["kind"]].detach().clone()
    z = m._pre(b.x_in)
    _, plain = m.reconstruct(b.x_in)
    assert m.inference_count(b.x_in) == float((plain != 0).sum())
    m.gate_scale = 1.5
    _, scaled = m.reconstruct(b.x_in)
    assert torch.equal(scaled != 0, z > 1.5 * theta) and int((scaled != 0).sum()) < int((plain != 0).sum())
    assert m.inference_count(b.x_in) == float((scaled != 0).sum())
    m2 = make(activation=activation, calibration=None)
    m2.fit_scales([b])
    m2.gate_scale = 1.5
    assert torch.equal(m2.training_step(b).acts, trained.acts)


# ------------------------------------------------ the tanh penalty and the pre-activation loss (stage 4b's baseline)

TANH = {"kind": "jumprelu", "bandwidth": 2.0, "initial_threshold": 0.1, "tanh_scale": 4.0, "preact_coefficient": 0.5}


def test_with_a_tanh_scale_the_count_the_penalty_sees_is_the_summed_tanh_of_the_activations():
    m = make(activation=TANH, calibration=None, aux=None)
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    count = out.counts["l0"]
    assert torch.allclose(count.ste, torch.tanh(4.0 * out.acts).sum(-1).to(count.ste.dtype), atol=1e-6)
    assert torch.equal(count.hard, (out.acts != 0).sum(-1).float())
    count.ste.sum().backward()
    assert torch.count_nonzero(m.W_enc.grad) > 0 and torch.count_nonzero(m.threshold.grad) > 0   # it shrinks activations and moves thresholds


def test_the_pre_activation_loss_pulls_up_what_is_under_its_threshold():
    m = make(activation=TANH, calibration=None, aux=None)
    b = batch()
    m.fit_scales([b])
    with torch.no_grad():
        m.threshold.fill_(0.4)
    out = m.training_step(b)
    shortfall = torch.relu(0.4 - m._pre(b.x_in)).sum(-1).mean()
    assert out.aux_loss.item() == pytest.approx(0.5 * shortfall.item(), rel=1e-5) and out.aux_loss.item() > 0
    out.aux_loss.backward()
    assert torch.count_nonzero(m.W_enc.grad) > 0
    plain = make(activation={**TANH, "preact_coefficient": None}, calibration=None, aux=None)
    plain.fit_scales([b])
    assert plain.training_step(b).aux_loss.item() == 0.0


# ----------------------- the threshold that ships: the mean of its log over the last steps (lead author, 2026-11-15)

AVERAGED = {**NORMALISED, "normalised": {"gain": 0.2, "elasticity_decay": 0.0}, "average_from_step": 2}


def test_the_shipped_threshold_is_the_geometric_mean_of_the_threshold_over_the_steps_from_the_one_named():
    m = make(activation=AVERAGED, calibration=None)
    batches = [batch(seed=s) for s in (1, 2, 3, 4)]
    m.fit_scales(batches[:1])
    after = []
    for b in batches:
        out = m.training_step(b)
        m.after_optimizer_step()
        after.append(m.global_threshold.item())
    shipped = math.exp((math.log(after[2]) + math.log(after[3])) / 2)
    assert m.shipped_threshold().item() == pytest.approx(shipped, rel=1e-5) and shipped != pytest.approx(after[3], rel=1e-3)
    z = torch.relu(m._pre(batches[0].x_in))
    _, acts = m.reconstruct(batches[0].x_in)
    assert torch.equal(acts != 0, z > m.shipped_threshold())            # inference gates with the mean
    assert float(m.inference_gate()) == pytest.approx(shipped, rel=1e-5)
    before = m.global_threshold.item()
    out = m.training_step(batches[0])
    assert torch.equal(out.acts != 0, (z > before).detach())            # training goes on with the last value
    m.use_last_value = True
    _, acts = m.reconstruct(batches[0].x_in)
    assert torch.equal(acts != 0, z > m.global_threshold)               # and the last value can still be scored


def test_before_the_averaging_starts_and_without_it_the_shipped_threshold_is_the_last_value():
    for activation in (AVERAGED, NORMALISED):
        m = make(activation=activation, calibration=None)
        b = batch()
        m.fit_scales([b])
        m.training_step(b)
        m.after_optimizer_step()
        assert m.shipped_threshold().item() == m.global_threshold.item()


def test_the_average_survives_a_save_and_a_load():
    m = make(activation=AVERAGED, calibration=None)
    b = batch()
    m.fit_scales([b])
    for _ in range(4):
        m.training_step(b)
        m.after_optimizer_step()
    again = make(activation=AVERAGED, calibration=None, seed=3)
    again.load_state_dict(m.state_dict())
    assert again.shipped_threshold().item() == m.shipped_threshold().item() != m.global_threshold.item()


def test_on_a_logged_step_the_share_of_dead_latents_the_auxiliary_loss_reaches_is_reported():
    # a dead latent gets a gradient from the auxiliary loss only where its pre-activation is positive
    m = make(aux={"k": 3, "coefficient": 0.5, "dead_tokens": 1000})
    b = batch()
    m.fit_scales([b])
    m.calibrate([b])
    with torch.no_grad():
        m.threshold[:16] = 1e6
        m.tokens_since_fired[:16] = 5000
        m.b_enc[:4] = -1e6   # four of the sixteen dead latents are negative on every token
    assert "aux_reached" not in m.training_step(b).metrics
    m.diagnose = True
    assert m.training_step(b).metrics["aux_reached"] == pytest.approx(12 / 16)
    with torch.no_grad():
        m.tokens_since_fired[:] = 0
    assert m.training_step(b).metrics["aux_reached"] == 0.0   # nothing dead
