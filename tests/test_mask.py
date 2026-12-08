"""The neuron mask (T3): the model's own MLP neurons, kept or zeroed per token."""

import pytest
import torch

from lsae.config import NeuronMaskSection
from lsae.data.fused import fused_forward
from lsae.trainables.mask import NeuronMask

from helpers import tiny_model, tiny_tokens, unsettled

N_LAYERS, N_NEURONS = 2, 32   # the tiny model: 64 neurons in all


def tokens(n=8, seed=0):
    return torch.from_numpy(tiny_tokens(n, seed=seed)).long()


def make(model, first=1, **mask):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": mask, "calibration_batches": 2})
    return NeuronMask(section, model, first_position=first)


def thresholds(model, active=16.0, bandwidth=0.2, first=1):
    m = make(model, first=first, kind="threshold", bandwidth=bandwidth, initial_active=active)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


# ------------------------------------------------------------------ learned thresholds


def test_percentile_thresholds_start_with_about_the_asked_number_of_active_neurons():
    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)
    out = m.training_step(tokens(seed=0))
    assert out.metrics["active"] == pytest.approx(16.0, rel=0.15)
    assert out.counts["active"].hard.shape == (8 * 11,)          # one count per scored token
    per_layer = [out.metrics[f"active_l{layer}"] for layer in range(N_LAYERS)]
    assert sum(per_layer) == pytest.approx(out.metrics["active"], rel=1e-5)


def test_every_neuron_in_every_layer_starts_kept_on_the_same_share_of_tokens():
    """Later layers too: their thresholds are set with the earlier layers already masked."""
    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)
    calibration = torch.cat([tokens(seed=0), tokens(seed=1)])
    kept = m.kept(calibration)                                   # [contexts, positions, layers, neurons]
    rate = kept[:, 1:].float().mean((0, 1))
    assert rate.shape == (N_LAYERS, N_NEURONS)
    assert torch.allclose(rate, torch.full_like(rate, 16 / 64), atol=1e-6)


def test_a_mask_that_keeps_everything_leaves_the_model_as_it_was():
    model = unsettled(tiny_model())
    m = thresholds(model)
    with torch.no_grad():
        m.threshold.fill_(0.0)
    out = m.training_step(tokens())
    assert out.task_loss.item() == pytest.approx(0.0, abs=1e-6)
    assert out.metrics["active"] == pytest.approx(64.0, rel=0.02)   # all but activations of exactly zero


def test_the_loss_is_the_divergence_from_the_unmodified_model_and_grows_as_more_is_masked():
    model = unsettled(tiny_model())
    loose, tight = thresholds(model, active=32.0), thresholds(model, active=4.0)
    kl_loose, kl_tight = loose.training_step(tokens()).task_loss, tight.training_step(tokens()).task_loss
    assert 0 < kl_loose.item() < kl_tight.item()
    # by hand, for the tight mask: KL(clean || masked), mean over scored positions
    clean = fused_forward(model, tokens()).logits.log_softmax(-1)
    keep = tight.kept(tokens())
    masked = fused_forward(model, tokens(), mlp_post=lambda layer, acts: acts * keep[:, :, layer]).logits.log_softmax(-1)
    by_hand = (clean.exp() * (clean - masked)).sum(-1)[:, 1:].mean()
    assert kl_tight.item() == pytest.approx(by_hand.item(), rel=1e-4)


def test_training_and_inference_apply_the_same_mask():
    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)
    out = m.training_step(tokens(seed=3))
    logits, counts = m.masked_logits(tokens(seed=3))
    assert torch.equal(out.counts["active"].hard, counts[:, 1:].sum(-1).flatten())
    clean = fused_forward(model, tokens(seed=3)).logits.log_softmax(-1)
    kl = (clean.exp() * (clean - logits.log_softmax(-1))).sum(-1)[:, 1:].mean()
    assert out.task_loss.item() == pytest.approx(kl.item(), rel=1e-6)


def test_the_first_position_is_masked_like_any_other_but_neither_counted_nor_scored():
    model = unsettled(tiny_model())
    with_first, without = thresholds(model, first=0), thresholds(model, first=1)
    a, b = with_first.training_step(tokens()), without.training_step(tokens())
    assert a.counts["active"].hard.shape == (8 * 12,) and b.counts["active"].hard.shape == (8 * 11,)
    assert b.n_tokens == 8 * 11


def test_thresholds_learn_from_the_divergence_and_from_the_count_and_the_model_does_not_move():
    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)
    out = m.training_step(tokens())
    out.task_loss.backward(retain_graph=True)
    from_kl = m.threshold.grad.clone()
    assert from_kl.abs().sum() > 0
    m.threshold.grad = None
    out.counts["active"].ste.mean().backward()
    from_count = m.threshold.grad
    assert (from_count <= 0).all() and (from_count < 0).any()      # raising a threshold never adds active neurons
    assert [name for name, _ in m.named_parameters()] == ["threshold"]
    assert all(p.grad is None for p in model.parameters())


def test_the_kernel_width_follows_each_neurons_own_scale():
    model = unsettled(tiny_model())
    m = thresholds(model, bandwidth=0.2)
    assert m.scale.shape == (N_LAYERS, N_NEURONS) and (m.scale > 0).all()
    calibration = torch.cat([tokens(seed=0), tokens(seed=1)])
    acts = torch.stack([fused_forward(model, calibration, capture={(l, "mlp_post")}).captured[l, "mlp_post"]
                        for l in range(N_LAYERS)], dim=2)
    assert torch.allclose(m.scale, acts[:, 1:].abs().mean((0, 1)), rtol=1e-4)


def test_only_thresholds_and_scales_are_saved_not_the_model():
    m = thresholds(unsettled(tiny_model()))
    assert set(m.state_dict()) == {"threshold", "scale", "baseline", "prepared", "steps"}


def test_an_unprepared_mask_is_refused():
    m = make(tiny_model(), kind="threshold", bandwidth=0.2, initial_active=16.0)
    with pytest.raises(RuntimeError, match="prepare"):
        m.training_step(tokens())


# ------------------------------------------------------------------ the top-k baselines


def test_per_layer_top_k_keeps_exactly_k_neurons_per_token_in_each_layer_by_magnitude():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5])
    m.prepare([tokens()])
    kept = m.kept(tokens())
    assert (kept[:, :, 0].sum(-1) == 3).all() and (kept[:, :, 1].sum(-1) == 5).all()
    # in layer 0, which the mask reaches first, the kept neurons are the three largest in magnitude
    acts = fused_forward(model, tokens(), capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    top = acts.abs().topk(3, dim=-1).indices
    assert kept[:, :, 0].gather(-1, top).all()
    out = m.training_step(tokens())
    assert out.metrics["active"] == pytest.approx(8.0) and out.metrics["active_l1"] == pytest.approx(5.0)


def test_pooled_top_k_keeps_k_per_token_over_all_layers_ranked_on_scaled_activations():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_pooled", k=10)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    kept = m.kept(tokens())
    assert (kept.sum((-1, -2)) == 10).all()
    assert kept[:, :, 0].sum(-1).float().std() > 0                  # the split between layers varies by token
    # ranked on the unmodified model's activations divided by each neuron's scale
    clean = torch.stack([fused_forward(model, tokens(), capture={(l, "mlp_post")}).captured[l, "mlp_post"]
                         for l in range(N_LAYERS)], dim=2)
    score = (clean.abs() / m.scale).flatten(2)
    assert torch.equal(kept.flatten(2), torch.zeros_like(score, dtype=torch.bool).scatter(-1, score.topk(10).indices, True))


def test_a_top_k_mask_has_nothing_to_train():
    m = make(tiny_model(), kind="topk_layer", k=[3, 5])
    assert list(m.parameters()) == []


# ------------------------------------------------------------------ what a dropped neuron is set to


def mean_off(model, first=1, **mask):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": mask, "calibration_batches": 2,
                                                "off_value": "mean"})
    m = NeuronMask(section, model, first_position=first)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


def clean_activations(model, batch):
    return torch.stack([fused_forward(model, batch, capture={(l, "mlp_post")}).captured[l, "mlp_post"]
                        for l in range(N_LAYERS)], dim=2)


def test_by_default_a_dropped_neuron_is_zero_and_the_baseline_is_zero():
    m = thresholds(unsettled(tiny_model()))
    assert m.cfg.off_value == "zero" and torch.count_nonzero(m.baseline) == 0


def test_with_a_mean_off_value_a_dropped_neuron_takes_its_mean_and_magnitude_is_measured_from_it():
    model = unsettled(tiny_model())
    m = mean_off(model, kind="topk_layer", k=[3, 5])
    calibration = torch.cat([tokens(seed=0), tokens(seed=1)])
    clean = clean_activations(model, calibration)
    assert torch.allclose(m.baseline, clean[:, 1:].mean((0, 1)), atol=1e-6)
    assert torch.allclose(m.scale, (clean[:, 1:] - m.baseline).abs().mean((0, 1)), rtol=1e-4)
    # layer 0: the three neurons furthest from their means are kept as they are, the rest sit at their means
    seen = fused_forward(model, tokens(), mlp_post=lambda layer, acts: m._mask_layer(layer, acts, None, False)[0],
                         capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    acts = clean_activations(model, tokens())[:, :, 0]
    furthest = (acts - m.baseline[0]).abs().topk(3, dim=-1).indices
    keep = torch.zeros_like(acts, dtype=torch.bool).scatter(-1, furthest, True)
    assert torch.allclose(seen, torch.where(keep, acts, m.baseline[0].expand_as(acts)), atol=1e-6)


def test_mean_off_thresholds_keep_what_is_far_from_the_mean_and_everything_kept_is_the_model_itself():
    model = unsettled(tiny_model())
    m = mean_off(model, kind="threshold", bandwidth=0.2, initial_active=16.0)
    kept = m.kept(torch.cat([tokens(seed=0), tokens(seed=1)]))
    assert torch.allclose(kept[:, 1:].float().mean((0, 1)), torch.full((N_LAYERS, N_NEURONS), 16 / 64), atol=1e-6)
    with torch.no_grad():
        m.threshold.fill_(0.0)
    assert m.training_step(tokens()).task_loss.item() == pytest.approx(0.0, abs=1e-6)


def test_mean_off_loses_less_than_zeroing_at_the_same_number_of_kept_neurons():
    model = unsettled(tiny_model())
    zero = make(model, kind="topk_layer", k=[4, 4])
    zero.prepare([tokens(seed=0), tokens(seed=1)])
    mean = mean_off(model, kind="topk_layer", k=[4, 4])
    assert mean.training_step(tokens(seed=3)).task_loss < zero.training_step(tokens(seed=3)).task_loss


def test_thresholds_still_learn_with_a_mean_off_value():
    model = unsettled(tiny_model())
    m = mean_off(model, kind="threshold", bandwidth=0.2, initial_active=16.0)
    out = m.training_step(tokens())
    (out.task_loss + 0.1 * out.counts["active"].ste.mean()).backward()
    assert m.threshold.grad.abs().sum() > 0
    assert set(m.state_dict()) == {"threshold", "scale", "baseline", "prepared", "steps"}


# ------------------------------------------------------------------ top-k by what a neuron writes


def out_norms(model):
    """The norm of each neuron's output weights: how far a unit of its activation moves the residual stream."""
    return torch.stack([model.blocks[layer].mlp.W_out.norm(dim=-1) for layer in range(N_LAYERS)])


def test_per_layer_top_k_can_rank_by_the_size_of_what_each_neuron_writes():
    model = unsettled(tiny_model())
    with torch.no_grad():
        model.blocks[0].mlp.W_out[:4] *= 50.0                     # four neurons whose output is large whatever they do
    by_size, by_write = mean_off(model, kind="topk_layer", k=[3, 5]), mean_off(model, kind="topk_layer", k=[3, 5], score="contribution")
    batch = tokens(seed=3)
    kept = by_write.kept(batch)
    assert (kept[:, :, 0].sum(-1) == 3).all() and (kept[:, :, 1].sum(-1) == 5).all()
    acts = clean_activations(model, batch)[:, :, 0]               # layer 0 sees the unmodified model
    score = (acts - by_write.baseline[0]).abs() * out_norms(model)[0]
    assert torch.equal(kept[:, :, 0], torch.zeros_like(score, dtype=torch.bool).scatter(-1, score.topk(3).indices, True))
    assert kept[:, :, 0, :4].float().mean() > 0.6 > by_size.kept(batch)[:, :, 0, :4].float().mean()


def test_pooled_top_k_can_rank_all_layers_by_the_size_of_what_each_neuron_writes():
    model = unsettled(tiny_model())
    m = mean_off(model, kind="topk_pooled", k=10, score="contribution")
    batch = tokens(seed=3)
    kept = m.kept(batch)
    assert (kept.sum((-1, -2)) == 10).all()
    score = ((clean_activations(model, batch) - m.baseline).abs() * out_norms(model)).flatten(2)
    assert torch.equal(kept.flatten(2), torch.zeros_like(score, dtype=torch.bool).scatter(-1, score.topk(10).indices, True))


def test_the_ranking_is_by_magnitude_unless_said_and_the_output_norms_are_not_saved():
    model = unsettled(tiny_model())
    assert NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2,
                                             "mask": {"kind": "topk_layer", "k": [3, 5]}}).mask.score == "magnitude"
    m = mean_off(model, kind="topk_layer", k=[3, 5], score="contribution")
    assert set(m.state_dict()) == {"scale", "baseline", "prepared", "steps"}
    with pytest.raises(ValueError):
        make(model, kind="topk_layer", k=[3, 5], score="importance")


# ------------------------------------------------------------------ a model with gated MLPs


def test_the_mask_works_on_a_gated_model_through_its_own_hooks():
    from helpers import tiny_gated_model
    from lsae.evaluation.mask import evaluate_mask

    model = unsettled(tiny_gated_model())
    m = mean_off(model, kind="threshold", bandwidth=0.2, initial_active=16.0)
    calibration = torch.cat([tokens(seed=0), tokens(seed=1)])
    rate = m.kept(calibration)[:, 1:].float().mean((0, 1))
    assert torch.allclose(rate, torch.full_like(rate, 16 / 64), atol=1e-6)     # every neuron starts kept equally often
    out = m.training_step(tokens())
    assert out.task_loss.item() > 0
    (out.task_loss + 0.01 * out.counts["active"].ste.mean()).backward()
    assert m.threshold.grad.abs().sum() > 0 and all(p.grad is None for p in model.parameters())

    with torch.no_grad():
        m.threshold.fill_(0.0)
    everything = evaluate_mask(model, m, tiny_tokens(8, seed=5), batch_contexts=4, drop_first_position=True, device="cpu")
    assert everything["kl"] == pytest.approx(0.0, abs=1e-6) and everything["top1_agreement"] == 1.0

    top = mean_off(model, kind="topk_layer", k=[3, 5], score="contribution")
    assert (top.kept(tokens())[:, :, 1].sum(-1) == 5).all()


# ------------------------------------------------------------------ per-layer thresholds and the average (plan of 2026-11-17, task 2)


def test_one_threshold_per_layer_starts_where_each_layer_keeps_its_share_of_the_budget():
    model = unsettled(tiny_model())
    m = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, per="layer")
    calibration = [tokens(seed=0), tokens(seed=1)]
    m.prepare(calibration)
    assert m.threshold.shape == (N_LAYERS, 1)
    kept = m.kept(torch.cat(calibration))[:, 1:]                       # [contexts, positions, layers, neurons]
    per_layer = kept.sum(-1).float().mean((0, 1))
    assert torch.allclose(per_layer, torch.full_like(per_layer, 16 / N_LAYERS), atol=1.0)


def test_a_per_layer_threshold_learns_from_the_divergence():
    model = unsettled(tiny_model())
    m = make(model, kind="threshold", bandwidth=0.5, initial_active=16.0, per="layer")
    m.prepare([tokens(seed=0), tokens(seed=1)])
    out = m.training_step(tokens(seed=2))
    (out.task_loss + 0.01 * out.counts["active"].ste.mean()).backward()
    assert m.threshold.grad is not None and m.threshold.grad.shape == (N_LAYERS, 1) and bool((m.threshold.grad != 0).all())


def test_a_per_neuron_mask_is_as_before():
    model = unsettled(tiny_model())
    plain = thresholds(model)
    again = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, per="neuron")
    again.prepare([tokens(seed=0), tokens(seed=1)])
    assert torch.equal(plain.threshold, again.threshold)
    assert set(plain.state_dict()) == set(again.state_dict())


def averaging_mask(model, from_step):
    m = make(model, kind="threshold", bandwidth=0.5, initial_active=16.0, average_from_step=from_step)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


def test_the_averaged_threshold_is_the_mean_of_the_thresholds_after_each_step_from_the_step_named():
    model = unsettled(tiny_model())
    m = averaging_mask(model, from_step=2)
    optimizer = torch.optim.Adam(m.parameters(), lr=0.05)
    after = []
    for step in range(5):
        out = m.training_step(tokens(seed=step))
        optimizer.zero_grad()
        (out.task_loss + 0.05 * out.counts["active"].ste.mean()).backward()
        optimizer.step()
        m.after_optimizer_step()
        after.append(m.threshold.detach().clone())
    assert int(m.threshold_count) == 3                                  # steps 2, 3 and 4
    assert torch.allclose(m.averaged_threshold(), torch.stack(after[2:]).mean(0), rtol=1e-6)
    m.use_averaged = True
    averaged = m.kept(tokens(seed=9))
    m.use_averaged = False
    assert not torch.equal(averaged, m.kept(tokens(seed=9)))            # inference uses the last value unless asked


def test_a_threshold_at_zero_is_averaged_as_zero():
    model = unsettled(tiny_model())
    m = averaging_mask(model, from_step=0)
    with torch.no_grad():
        m.threshold.fill_(-1.0)
    m.after_optimizer_step()                                            # clamps to zero, then accumulates
    assert torch.equal(m.averaged_threshold(), torch.zeros_like(m.threshold))


def test_without_averaging_nothing_is_kept_beside_the_thresholds():
    model = unsettled(tiny_model())
    assert int(thresholds(model).threshold_count) == 0


# ------------------------------------------------------------------ random, inverse and attribution (plan of 2026-11-17, task 3)


def test_random_selection_keeps_exactly_k_differs_between_tokens_and_repeats_for_one_seed_and_batch():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5], score="random", seed=7)
    m.prepare([tokens()])
    kept = m.kept(tokens())
    assert (kept[:, :, 0].sum(-1) == 3).all() and (kept[:, :, 1].sum(-1) == 5).all()
    assert not torch.equal(kept[0, 1, 0], kept[0, 2, 0])
    assert torch.equal(kept, m.kept(tokens()))
    other = make(model, kind="topk_layer", k=[3, 5], score="random", seed=8)
    other.prepare([tokens()])
    assert not torch.equal(kept, other.kept(tokens()))


def test_inverse_selection_keeps_the_smallest_magnitudes():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_layer", k=[3, 5], score="inverse")
    m.prepare([tokens()])
    kept = m.kept(tokens())
    acts = fused_forward(model, tokens(), capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    bottom = acts.abs().topk(3, dim=-1, largest=False).indices
    assert (kept[:, :, 0].sum(-1) == 3).all() and kept[:, :, 0].gather(-1, bottom).all()


def test_absolute_selection_ranks_by_the_activation_itself_and_still_drops_to_the_mean():
    model = unsettled(tiny_model())

    def built(off_value, **mask):
        section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "off_value": off_value,
                                                    "mask": {"kind": "topk_layer", "k": [3, 5], **mask}})
        m = NeuronMask(section, model, first_position=1)
        m.prepare([tokens()])
        return m

    m = built("mean", score="absolute")
    kept = m.kept(tokens())
    acts = fused_forward(model, tokens(), capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    assert torch.equal(kept[:, :, 0], torch.zeros_like(kept[:, :, 0]).scatter_(-1, acts.abs().topk(3, dim=-1).indices, True))
    assert m.baseline.abs().sum() > 0                                  # dropped neurons still go to their mean
    assert not torch.equal(kept, built("mean").kept(tokens()))         # the distance from the mean chooses differently
    # with dropped neurons at zero the two scores agree (first layer: later layers see different inputs)
    assert torch.equal(kept[:, :, 0], built("zero").kept(tokens())[:, :, 0])


def test_attribution_keeps_the_k_largest_activation_times_loss_gradient_and_falls_back_at_the_last_position():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_pooled", k=10, score="attribution")
    m.prepare([tokens(seed=0), tokens(seed=1)])
    batch = tokens(seed=3)
    kept = m.kept(batch)
    assert (kept.sum((-1, -2)) == 10).all()
    # the score, computed here with autograd on the unmodified model: the total derivative of the loss with respect to
    # each layer's activations, through every later layer (a shift added to each layer, not a detached copy)
    shifts, acts = {}, {}

    def shift(layer, value):
        acts[layer] = value.detach()
        shifts[layer] = torch.zeros_like(value, requires_grad=True)
        return value + shifts[layer]

    logits = fused_forward(model, batch, mlp_post=shift).logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), batch[:, 1:].flatten(), reduction="none")
    total = torch.autograd.grad(loss.view(batch.shape[0], -1)[:, 1:].sum(), [shifts[l] for l in range(N_LAYERS)])
    grads = torch.stack(total, dim=2)
    acts = torch.stack([acts[l] for l in range(N_LAYERS)], dim=2)
    score = ((acts - m.baseline).abs() * grads.abs()).flatten(2)
    score[:, -1] = ((acts - m.baseline).abs() / m.scale).flatten(2)[:, -1]
    expected = torch.zeros_like(score, dtype=torch.bool).scatter(-1, score.topk(10).indices, True)
    assert torch.equal(kept.flatten(2), expected)


# ------------------------------------------------------------------ static hard-concrete gates (plan of 2026-11-17, task 4)


def hard_concrete(model, active=16.0):
    m = make(model, kind="hard_concrete", initial_active=active)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


def test_hard_concrete_gates_start_with_the_asked_expected_number_open():
    m = hard_concrete(unsettled(tiny_model()))
    assert m.log_alpha.shape == (N_LAYERS, N_NEURONS)
    assert m.expected_open().sum().item() == pytest.approx(16.0, abs=0.5)


def test_at_inference_the_same_k_neurons_are_kept_at_every_token_and_they_are_the_largest_gates():
    m = hard_concrete(unsettled(tiny_model()))
    with torch.no_grad():
        m.log_alpha.copy_(torch.randn(N_LAYERS, N_NEURONS, generator=torch.Generator().manual_seed(0)))
    kept = m.kept(tokens())
    assert (kept.sum((-1, -2)) == 16).all()
    assert (kept == kept[:1, :1]).all()                                 # one set for every token
    top = m.log_alpha.flatten().topk(16).indices
    assert kept[0, 0].flatten()[top].all()


def test_the_divergence_reaches_the_gates_and_the_expected_count_rises_with_every_gate():
    m = hard_concrete(unsettled(tiny_model()))
    out = m.training_step(tokens(seed=2))
    out.task_loss.backward(retain_graph=True)
    assert m.log_alpha.grad is not None and bool((m.log_alpha.grad != 0).any())
    m.log_alpha.grad = None
    out.counts["active"].ste.mean().backward()
    assert bool((m.log_alpha.grad > 0).all())
    assert out.counts["active"].hard.shape == (8 * 11,)


# ------------------------------------------------------------------ a linear correction (plan of 2026-11-17, task 5)


def corrected(model, train="correction", **mask):
    mask = mask or {"kind": "topk_layer", "k": [3, 5]}
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": mask, "calibration_batches": 2,
                                                "correction": "linear", "train": train})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    return m


def test_a_correction_at_its_zero_start_leaves_the_masked_model_as_it_was():
    for model in (unsettled(tiny_model()), __import__("helpers").unsettled(__import__("helpers").tiny_gated_model())):
        plain = make(model, kind="topk_layer", k=[3, 5])
        plain.prepare([tokens(seed=0), tokens(seed=1)])
        assert torch.equal(corrected(model).masked_logits(tokens())[0], plain.masked_logits(tokens())[0])


def test_training_the_correction_moves_only_the_correction():
    model = unsettled(tiny_model())
    m = corrected(model, kind="threshold", bandwidth=0.2, initial_active=16.0)
    before = m.threshold.detach().clone()
    optimizer = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=0.01)
    out = m.training_step(tokens(seed=2))
    (out.task_loss + 0.1 * out.counts["active"].ste.mean()).backward()
    assert m.threshold.grad is None
    assert m.correction_weight.grad is not None and bool((m.correction_weight.grad != 0).any())
    optimizer.step()
    m.after_optimizer_step()
    assert torch.equal(m.threshold, before)
    assert m.training_step(tokens(seed=2)).task_loss.item() != pytest.approx(out.task_loss.item(), rel=1e-9)
    assert {"correction_weight", "correction_bias"} <= set(m.state_dict())


def test_without_a_correction_a_mask_has_none():
    m = thresholds(unsettled(tiny_model()))
    assert not hasattr(m, "correction_weight") and "correction_weight" not in m.state_dict()


# ------------------------------------------------------------------ the published forms (plan of 2026-11-17, task 12)


def test_the_published_correction_starts_as_the_identity_on_the_masked_output_and_trains_both_maps():
    model = unsettled(tiny_model())
    m = corrected(model, kind="topk_layer", k=[3, 5])
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "mask": {"kind": "topk_layer", "k": [3, 5]},
                                                "calibration_batches": 2, "correction": "recon_skip", "train": "correction"})
    r = NeuronMask(section, model, first_position=1)
    r.prepare([tokens(seed=0), tokens(seed=1)])
    assert torch.equal(r.masked_logits(tokens())[0], m.masked_logits(tokens())[0])   # identity start: the masked model
    d = model.cfg.d_model
    assert torch.equal(r.correction_recon[0], torch.eye(d)) and r.correction_weight.abs().sum() == 0
    out = r.training_step(tokens(seed=2))
    out.task_loss.backward()
    assert bool((r.correction_recon.grad != 0).any()) and bool((r.correction_weight.grad != 0).any())


def test_hard_concrete_gates_can_start_all_open():
    model = unsettled(tiny_model())
    m = make(model, kind="hard_concrete", initial_active=16.0, initial_log_alpha=10.0)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    assert torch.equal(m.log_alpha, torch.full_like(m.log_alpha, 10.0))
    assert m.expected_open().sum().item() == pytest.approx(N_LAYERS * N_NEURONS, rel=1e-3)


# ------------------------------------------------------------------ counterfactual off values (plan of 2026-11-17, task 11)


def test_with_the_counterfactual_equal_to_the_input_the_masked_model_is_the_model_at_any_budget():
    model = unsettled(tiny_model())
    batch = tokens(seed=3)
    clean = fused_forward(model, batch).logits
    for m in (thresholds(model, active=4.0), make(model, kind="topk_layer", k=[3, 5])):
        if not bool(m.prepared):
            m.prepare([tokens(seed=0), tokens(seed=1)])
        assert torch.allclose(m.masked_logits(batch, counterfactual=batch)[0], clean, atol=1e-5)


def test_with_every_neuron_kept_it_is_the_clean_run_and_with_none_kept_the_counterfactual_run():
    model = unsettled(tiny_model())
    batch, other = tokens(seed=3), tokens(seed=4)
    m = thresholds(model)
    with torch.no_grad():
        m.threshold.fill_(0.0)
    assert torch.allclose(m.masked_logits(batch, counterfactual=other)[0], fused_forward(model, batch).logits, atol=1e-5)
    with torch.no_grad():
        m.threshold.fill_(1e9)
    captured = {}
    for layer in range(N_LAYERS):
        captured[layer] = fused_forward(model, other, capture={(layer, "mlp_post")}).captured[layer, "mlp_post"]
    patched = fused_forward(model, batch, mlp_post=lambda layer, acts: captured[layer]).logits
    assert torch.allclose(m.masked_logits(batch, counterfactual=other)[0], patched, atol=1e-5)


def test_thresholds_learn_with_counterfactual_off_values():
    model = unsettled(tiny_model())
    m = thresholds(model)
    out = m.training_step(tokens(seed=3), counterfactual=tokens(seed=4))
    out.task_loss.backward()
    assert m.threshold.grad is not None and bool((m.threshold.grad != 0).any())


# ------------------------------------------------------------------ the joint correction test (plan addendum of 19 Nov)


def test_training_both_moves_the_thresholds_and_the_correction_each_at_its_own_rate():
    model = unsettled(tiny_model())
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "correction": "recon_skip",
                                                "train": "both", "correction_lr": 1e-3,
                                                "mask": {"kind": "threshold", "bandwidth": 0.2, "initial_active": 16.0}})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    out = m.training_step(tokens(seed=2))
    (out.task_loss + 0.1 * out.counts["active"].ste.mean()).backward()
    assert m.threshold.grad is not None and m.correction_recon.grad is not None
    groups = m.param_groups(0.1)
    rates = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert rates[id(m.threshold)] == 0.1 and rates[id(m.correction_recon)] == 1e-3 and rates[id(m.correction_weight)] == 1e-3
    assert all(g["base_lr"] == g["lr"] for g in groups)


def test_a_mask_without_a_correction_rate_has_one_group_at_the_runs_rate():
    m = thresholds(unsettled(tiny_model()))
    groups = m.param_groups(0.1)
    assert len(groups) == 1 and groups[0]["lr"] == 0.1


# ------------------------------------------------------------------ a kernel width per neuron (plan of 23 Nov, cause 2's fix)


def test_a_per_neuron_kernel_holds_the_same_share_of_each_neurons_calibration_tokens():
    model = unsettled(tiny_model())
    calibration = [tokens(seed=0), tokens(seed=1)]
    m = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, band_share=0.25)
    m.prepare(calibration)
    width = 0.2 / m.kernel_ratio                                   # each neuron's own width
    assert width.shape == m.threshold.shape and float(width.min()) > 0 and float(width.std()) > 0
    inside = torch.zeros_like(m.threshold)
    n = 0
    for batch in calibration:      # layer 0 sees the unmasked model's activations, as prepare did
        acts = m._clean_activations(batch)[:, 1:, 0]
        size = (acts - m.baseline[0]).abs() / m.scale[0]
        inside[0] += ((size - m.threshold[0]).abs() < width[0] / 2).flatten(0, 1).float().sum(0)
        n += acts.shape[0] * acts.shape[1]
    assert (inside[0] / n).mean().item() == pytest.approx(0.25, abs=0.02)
    assert float((inside[0] / n).max() - (inside[0] / n).min()) <= 2 / n + 1e-6      # the same count for every neuron


def test_a_per_neuron_kernel_changes_which_tokens_carry_gradient_and_nothing_about_what_is_kept():
    model = unsettled(tiny_model())
    plain = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0)
    own = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, band_share=0.25)
    for m in (plain, own):
        m.prepare([tokens(seed=0), tokens(seed=1)])
    assert torch.equal(plain.threshold, own.threshold)
    assert torch.equal(plain.masked_logits(tokens(seed=2))[0], own.masked_logits(tokens(seed=2))[0])
    grads = []
    for m in (plain, own):
        out = m.training_step(tokens(seed=2))
        (out.task_loss + 0.1 * out.counts["active"].ste.mean()).backward()
        grads.append(m.threshold.grad.clone())
    assert not torch.allclose(grads[0], grads[1])
    with torch.no_grad():
        own.kernel_ratio.fill_(1.0)                                 # every width back to 0.2: the plain mask's gradient
    own.threshold.grad = None
    out = own.training_step(tokens(seed=2))
    (out.task_loss + 0.1 * out.counts["active"].ste.mean()).backward()
    assert torch.allclose(own.threshold.grad, grads[0], atol=1e-7)


# ------------------------------------------------------------------ top-k on a learned scale per neuron (improvement loop of 27 Nov)


def test_scaled_top_k_with_every_scale_at_one_is_top_k_and_keeps_exactly_k_whatever_the_scales():
    model = unsettled(tiny_model())
    plain = make(model, kind="topk_layer", k=[3, 5])
    scaled = make(model, kind="topk_scaled", k=[3, 5])
    for m in (plain, scaled):
        m.prepare([tokens()])
    assert torch.equal(plain.kept(tokens()), scaled.kept(tokens()))
    assert torch.equal(plain.masked_logits(tokens())[0], scaled.masked_logits(tokens())[0])
    with torch.no_grad():
        scaled.neuron_log_scale.copy_(torch.randn_like(scaled.neuron_log_scale))
    kept = scaled.kept(tokens())
    assert (kept[:, :, 0].sum(-1) == 3).all() and (kept[:, :, 1].sum(-1) == 5).all()
    assert not torch.equal(kept, plain.kept(tokens()))
    acts = fused_forward(model, tokens(), capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    score = (acts - scaled.baseline[0]).abs() * scaled.neuron_log_scale[0].exp()
    assert kept[:, :, 0].gather(-1, score.topk(3, dim=-1).indices).all()      # the k largest scaled magnitudes


def test_a_scale_gets_gradient_only_from_tokens_near_its_cut_off_and_the_training_value_is_the_inference_one():
    model = unsettled(tiny_model())
    m = make(model, kind="topk_scaled", k=[3, 5], bandwidth=0.5)
    m.prepare([tokens()])
    out = m.training_step(tokens())
    logits, counts = m.masked_logits(tokens())
    clean = fused_forward(model, tokens()).logits.log_softmax(-1)
    kl = (clean.exp() * (clean - logits.log_softmax(-1))).sum(-1)[:, 1:].mean()
    assert out.task_loss.item() == pytest.approx(kl.item(), rel=1e-5) and out.metrics["active"] == 8.0
    out.task_loss.backward()
    grad = m.neuron_log_scale.grad
    assert grad is not None and (grad != 0).any() and not (grad != 0).all()
    # a neuron whose magnitude is never within the kernel of any token's cut-off gets none: check layer 1 by hand
    kept = m.kept(tokens())[:, :, 1]
    acts = fused_forward(model, tokens(), capture={(1, "mlp_post")}, mlp_post=lambda i, a: m._mask_layer(i, a, None, False)[0] if i < 1 else a).captured[1, "mlp_post"]
    magnitude = (acts - m.baseline[1]).abs()
    top = magnitude.topk(6, dim=-1).values
    cut = ((top[..., 4] + top[..., 5]) / 2).unsqueeze(-1)
    near = ((magnitude / cut - 1).abs() < 0.25).any(0).any(0)
    assert not (grad[1] != 0)[~near].any()
    assert kept.sum(-1).eq(5).all()


def test_scaled_top_k_under_train_correction_leaves_the_scales_fixed():
    model = unsettled(tiny_model())
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "correction": "recon_skip",
                                                "train": "correction", "mask": {"kind": "topk_scaled", "k": [3, 5]}})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens()])
    m.training_step(tokens()).task_loss.backward()
    assert m.neuron_log_scale.grad is None and m.correction_bias.grad is not None


def test_a_warm_start_takes_over_the_baselines_correction_and_starts_as_that_baseline():
    model = unsettled(tiny_model())

    def built(kind, **extra):
        section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "off_value": "mean",
                                                    "correction": "recon_skip", "mask": {"kind": kind, "k": [3, 5]}, **extra})
        return NeuronMask(section, model, first_position=1)

    base = built("topk_layer", train="correction")
    base.prepare([tokens()])
    with torch.no_grad():
        base.correction_weight.normal_(std=0.05)
        base.correction_recon.add_(torch.randn_like(base.correction_recon) * 0.05)
        base.correction_bias.normal_(std=0.05)
    warm = built("topk_scaled", train="both", init_correction=True)
    warm.load_mask(base.state_dict())
    assert torch.equal(warm.correction_recon, base.correction_recon) and torch.equal(warm.baseline, base.baseline)
    assert torch.equal(warm.masked_logits(tokens())[0], base.masked_logits(tokens())[0])     # not worse at step 0: the same model
    cold = built("topk_scaled", train="both")
    cold.load_mask(base.state_dict())
    assert torch.equal(cold.correction_weight, torch.zeros_like(cold.correction_weight))      # as every run before: a fresh correction


def test_layer_cut_units_start_the_thresholds_as_one_magnitude_cut_off_per_layer():
    model = unsettled(tiny_model())
    cut = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, units="layer_cut")
    layer = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, per="layer")
    for m in (cut, layer):
        m.prepare([tokens(seed=0), tokens(seed=1)])
    assert torch.equal(cut.threshold, torch.ones_like(cut.threshold))
    assert all(cut.scale[i].unique().numel() == 1 for i in range(2))                      # one unit per layer
    assert torch.equal(cut.kept(tokens(seed=0)), layer.kept(tokens(seed=0)))              # the per-layer cut-off, exactly
    kept = cut.kept(tokens(seed=0))[:, 1:]
    assert kept.sum((-1, -2)).float().mean().item() == pytest.approx(16.0, rel=0.1)       # about 16 a token, not exactly: the count is free
    acts = fused_forward(model, tokens(seed=0), capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    magnitude = (acts - cut.baseline[0]).abs()[:, 1:]
    assert torch.equal(kept[:, :, 0], magnitude > cut.scale[0, 0])                        # inside a layer: the largest magnitudes
    out = cut.training_step(tokens(seed=0))
    out.task_loss.backward()
    assert (cut.threshold.grad != 0).any()


def test_a_tracked_cut_off_follows_the_batch_and_trains_nothing_about_the_selection():
    model = unsettled(tiny_model())
    m = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, units="layer_cut", track_cut=1.0)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    with torch.no_grad():
        m.scale.mul_(3.0)                                    # a cut-off far too high, as after a drift
    assert m.kept(tokens(seed=0))[:, 1:].sum((-1, -2)).float().mean().item() < 8
    m.training_step(tokens(seed=0)).task_loss.backward()     # one step at rate 1: the batch's own cut-off (and the pass still differentiates)
    kept = m.kept(tokens(seed=0))[:, 1:]
    assert kept.sum((-1, -2)).float().mean().item() == pytest.approx(16.0, rel=0.15)
    assert torch.equal(m.threshold, torch.ones_like(m.threshold))
    assert all(m.scale[i].unique().numel() == 1 for i in range(2))
    before = m.scale.clone()
    m.kept(tokens(seed=1)); m.masked_logits(tokens(seed=1))  # scoring does not move it
    assert torch.equal(m.scale, before)
    slow = make(model, kind="threshold", bandwidth=0.2, initial_active=16.0, units="layer_cut", track_cut=0.5)
    slow.prepare([tokens(seed=0), tokens(seed=1)])
    start = slow.scale.clone()
    with torch.no_grad():
        slow.scale.mul_(3.0)
    slow.training_step(tokens(seed=0))
    assert (slow.scale < 3.0 * start).all() and (slow.scale > 1.2 * start).all()        # half of the way


def test_the_method_with_a_tracked_cut_off_absorbs_a_drift_and_still_trains_its_thresholds():
    """Repair of 7 Dec: thresholds trained while each layer's cut-off follows the batch. A drift of the activations
    (here: a cut-off three times too high) is taken up by the cut-off, the thresholds stay where they are and still
    get their gradient, and scoring does not move the cut-off."""
    model = unsettled(tiny_model())
    m = make(model, kind="threshold", bandwidth=0.5, initial_active=16.0, units="layer_cut", track_cut=1.0)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    assert m.threshold.requires_grad
    with torch.no_grad():
        m.scale.mul_(3.0)
    out = m.training_step(tokens(seed=0))
    out.task_loss.backward()
    assert (m.threshold.grad != 0).any()                                                  # the selection is trained
    assert torch.equal(m.threshold.detach(), torch.ones_like(m.threshold))                # and was not what moved
    assert out.counts["active"].hard.float().mean().item() == pytest.approx(16.0, rel=0.15)   # the step itself ran at the batch's cut-off
    before = m.scale.clone()
    m.masked_logits(tokens(seed=1))
    assert torch.equal(m.scale, before)


# ------------------------------------------------------------------ a learned split of K across layers (Amendment 1, D1 and D2)


def split_mask(model, **mask):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2,
                                                "mask": {"kind": "topk_scaled", "k": [4, 4], "learn_split": True, **mask}})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens()])
    return m


def test_a_learned_split_starts_as_top_k_and_keeps_exactly_k_in_total_at_inference_whatever_it_learns():
    model = unsettled(tiny_model())
    plain = make(model, kind="topk_layer", k=[4, 4])
    plain.prepare([tokens()])
    m = split_mask(model)
    assert m.split_counts() == [4, 4] and torch.equal(m.kept(tokens()), plain.kept(tokens()))
    out = m.training_step(tokens())
    assert out.metrics["active"] == 8.0 and out.metrics["active_l0"] == 4.0          # in training too, at the start
    with torch.no_grad():
        m.layer_log_shift.copy_(torch.tensor([0.6, -0.6]))
    for _ in range(300):                                                             # the running mean follows the shifts
        m.training_step(tokens())
    counts = m.split_counts()
    assert sum(counts) == 8 and counts[0] > 4 > counts[1]
    kept = m.kept(tokens())
    assert (kept[:, :, 0].sum(-1) == counts[0]).all() and (kept[:, :, 1].sum(-1) == counts[1]).all()   # exact at every token
    acts = fused_forward(model, tokens(), capture={(0, "mlp_post")}).captured[0, "mlp_post"]
    magnitude = (acts - m.baseline[0]).abs()
    assert kept[:, :, 0].gather(-1, magnitude.topk(counts[0], dim=-1).indices).all()                    # still the layer's ranking


def test_a_layers_shift_gets_a_gradient_from_the_loss_and_raises_the_count_the_multiplier_sees():
    model = unsettled(tiny_model())
    m = split_mask(model, bandwidth=0.6)
    out = m.training_step(tokens())
    count = out.counts["active"].ste
    grads = torch.autograd.grad(count.sum(), m.layer_log_shift, retain_graph=True)[0]
    assert (grads > 0).all()                                   # a larger shift lets more of the ranking in
    out.task_loss.backward()
    assert m.layer_log_shift.grad is not None and (m.layer_log_shift.grad != 0).any()
    assert m.neuron_log_scale.grad is not None and (m.neuron_log_scale.grad != 0).any()
    alone = split_mask(model, learn_scale=False, bandwidth=0.6)                      # D2: the split alone
    alone.training_step(tokens()).task_loss.backward()
    assert alone.neuron_log_scale.grad is None and (alone.layer_log_shift.grad != 0).any()
    assert [n for n, p in alone.named_parameters() if p.requires_grad] == ["layer_log_shift"]


def test_a_learned_split_starts_from_a_finished_top_k_baseline_as_that_baseline():
    model = unsettled(tiny_model())
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "off_value": "mean", "correction": "recon_skip",
                                                "train": "correction", "mask": {"kind": "topk_layer", "k": [4, 4]}})
    base = NeuronMask(section, model, first_position=1)
    base.prepare([tokens()])
    with torch.no_grad():
        base.correction_weight.normal_(std=0.05)
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "off_value": "mean", "correction": "recon_skip",
                                                "train": "both", "init_correction": True,
                                                "mask": {"kind": "topk_scaled", "k": [4, 4], "learn_split": True}})
    warm = NeuronMask(section, model, first_position=1)
    warm.load_mask(base.state_dict())
    assert torch.equal(warm.masked_logits(tokens())[0], base.masked_logits(tokens())[0])


def test_sliced_gradients_are_the_gradients_autograd_gives_for_the_stacked_correction():
    """8 Dec, for Qwen3-14B on an 80 GB card: each layer's gradient of the correction's matrices goes straight into
    the stacked parameter's ``.grad``. Same numbers as autograd's own route, for one batch and for two summed, for
    the thresholds as well as the matrices; and nothing but ``.grad`` is touched."""
    def grads(sliced: bool, batches: int):
        torch.manual_seed(0)
        model = unsettled(tiny_model())
        section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "off_value": "mean", "correction": "recon_skip",
                                                    "train": "both", "slice_gradients": sliced,
                                                    "mask": {"kind": "threshold", "bandwidth": 0.5, "initial_active": 16.0, "units": "layer_cut", "track_cut": 0.05}})
        m = NeuronMask(section, model, first_position=1)
        m.prepare([tokens(seed=0), tokens(seed=1)])
        with torch.no_grad():   # away from the start, where the bypass is zero and the re-mixing the identity
            m.correction_weight.add_(0.01 * torch.randn_like(m.correction_weight))
            m.correction_recon.add_(0.01 * torch.randn_like(m.correction_recon))
            m.correction_bias.add_(0.01 * torch.randn_like(m.correction_bias))
        before = {n: p.detach().clone() for n, p in m.named_parameters()}
        for seed in range(batches):
            m.training_step(tokens(seed=seed)).task_loss.backward()
        assert all(torch.equal(before[n], p.detach()) for n, p in m.named_parameters())
        return {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}

    for batches in (1, 2):
        plain, sliced = grads(False, batches), grads(True, batches)
        assert set(plain) == set(sliced) == {"threshold", "correction_weight", "correction_bias", "correction_recon"}
        for name in plain:
            assert plain[name].abs().sum() > 0
            assert torch.allclose(plain[name], sliced[name], rtol=1e-6, atol=1e-9), name
            assert torch.equal(plain[name], sliced[name]) or name == "threshold" or (plain[name] - sliced[name]).abs().max() < 1e-7


def test_a_run_with_sliced_gradients_is_the_same_run(tmp_path):
    from lsae.config import RunConfig
    from lsae.run import execute
    from test_probe import probed

    finals = {}
    for name, sliced in (("plain", False), ("sliced", True)):
        model = unsettled(tiny_model())
        d = probed(tmp_path, name, mask={"kind": "threshold", "bandwidth": 0.5, "initial_active": 8.0, "units": "layer_cut", "track_cut": 0.05},
                   correction="recon_skip", train="both").to_dict()
        d["trainable"]["slice_gradients"] = sliced
        finals[name] = execute(RunConfig.model_validate(d), model=model)
    assert finals["sliced"]["eval_matched"]["kl"] == pytest.approx(finals["plain"]["eval_matched"]["kl"], rel=1e-6)
    assert finals["sliced"]["eval_matched"]["active"] == pytest.approx(finals["plain"]["eval_matched"]["active"], rel=1e-6)
