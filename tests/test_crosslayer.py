"""Stage 5 of the plan of 2026-11-14: cross-layer BatchTopK, one threshold on its score, and how each is scored."""

import math

import pytest
import torch

from test_clt import L, N_LATENTS, N_TOKENS, batch, fitted

K = 6
BATCHTOPK = {"kind": "cross_layer_batchtopk", "k": K, "warmup_from": None, "warmup_steps": 0, "threshold_from_step": 0}
THRESHOLD = {"kind": "cross_layer_threshold", "k": K, "warmup_from": None, "warmup_steps": 0, "initial_threshold": 0.01,
             "normalised": {"gain": 0.2, "elasticity_decay": 0.5}, "hand_over": {"steps": 2, "decay": 0.5}}


def scores(m, b):
    return torch.relu(m._pre(b.x_in)) * m.decoder_norms()


def test_cross_layer_batchtopk_spends_one_budget_over_all_tokens_and_layers_of_the_batch():
    m = fitted(activation=BATCHTOPK)
    b = batch()
    out = m.training_step(b)
    s = scores(m, b)
    cut = s.flatten().topk(K * N_TOKENS).values.min()
    assert torch.equal(out.acts != 0, s >= cut)
    per_token = out.counts["l0"].hard
    assert per_token.mean().item() == pytest.approx(K) and per_token.min() < per_token.max()
    assert torch.equal(out.acts[out.acts != 0], torch.relu(m._pre(b.x_in))[out.acts != 0])   # ranked by score, kept as activation


def test_its_budget_follows_the_same_schedule_as_cross_layer_topk():
    m = fitted(activation={**BATCHTOPK, "warmup_from": 3 * K, "warmup_steps": 4})
    b = batch()
    kept = []
    for _ in range(5):
        kept.append(m.training_step(b).counts["l0"].hard.mean().item())
        m.after_optimizer_step()
    assert kept == pytest.approx([18, 15, 12, 9, 6])


def test_the_published_threshold_of_a_latent_is_the_mean_over_batches_of_its_smallest_surviving_activation():
    m = fitted(activation={**BATCHTOPK, "threshold_from_step": 1})
    batches = [batch(seed=s) for s in (1, 2, 3)]
    smallest, fired = torch.zeros(L, N_LATENTS), torch.zeros(L, N_LATENTS)
    for index, b in enumerate(batches):
        acts = m.training_step(b).acts
        m.after_optimizer_step()
        if index >= 1:   # batches before threshold_from_step are left out
            on = (acts != 0).any(0)
            smallest += torch.where(acts != 0, acts, torch.full_like(acts, float("inf"))).amin(0).nan_to_num(posinf=0.0) * on
            fired += on
    theta = m.latent_thresholds()
    assert torch.allclose(theta[fired > 0], (smallest / fired)[fired > 0], rtol=1e-5)
    assert torch.isinf(theta[fired == 0]).all() and (fired == 0).any()     # a latent that never survived has none: it never fires


def test_a_batchtopk_transcoder_can_be_gated_four_ways_at_inference():
    m = fitted(activation=BATCHTOPK)
    b = batch()
    m.training_step(b)
    m.after_optimizer_step()
    z, s = torch.relu(m._pre(b.x_in)), scores(m, b)
    _, by_batch = m.reconstruct(b.x_in)                      # the default: the selection it was trained with
    assert torch.equal(by_batch != 0, s >= s.flatten().topk(K * N_TOKENS).values.min())
    m.inference_gate = "per_latent"
    _, per_latent = m.reconstruct(b.x_in)
    assert torch.equal(per_latent != 0, z > m.latent_thresholds())
    m.inference_gate = torch.full((L, N_LATENTS), 0.2)       # thresholds on the activation, one per latent
    assert torch.equal(m.reconstruct(b.x_in)[1] != 0, z > 0.2)
    m.inference_gate = 0.3                                    # one threshold on the score
    assert torch.equal(m.reconstruct(b.x_in)[1] != 0, s > 0.3)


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


def test_before_its_hand_over_the_threshold_gate_is_bit_identical_to_cross_layer_batchtopk():
    batches = [batch(seed=s) for s in (1, 2)]
    weights = []
    for activation in (BATCHTOPK, THRESHOLD):
        m = fitted(activation=activation)
        outs = _train(m, batches)
        weights.append([outs[-1].acts, m.W_enc.detach().clone()] + [w.detach().clone() for w in m.W_dec])
    for ours, theirs in zip(weights[1], weights[0]):
        assert torch.equal(ours, theirs)


def test_during_the_hand_over_the_threshold_follows_the_smallest_score_kept():
    m = fitted(activation=THRESHOLD)
    batches = [batch(seed=s) for s in (1, 2)]
    cuts = []
    for b in batches:
        cuts.append(scores(m, b).flatten().topk(K * N_TOKENS).values.min().item())
        _train(m, [b])
    assert m.score_threshold.item() == pytest.approx(math.exp(0.5 * math.log(cuts[0]) + 0.5 * math.log(cuts[1])), rel=1e-5)
    assert m.elasticity.item() > 0


def test_after_the_hand_over_one_threshold_on_the_score_gates_training_and_inference_and_takes_the_dual_step():
    m = fitted(activation=THRESHOLD)
    batches = [batch(seed=s) for s in (1, 2, 3)]
    _train(m, batches[:2])
    theta, before = m.score_threshold.item(), m.elasticity.item()
    s = scores(m, batches[2])
    _, at_inference = m.reconstruct(batches[2].x_in)
    out = m.training_step(batches[2])
    assert torch.equal(out.acts != 0, s > theta) and torch.equal(at_inference != 0, s > theta)
    l0 = out.counts["l0"].hard.mean().item()
    count = lambda scale: (s > theta * scale).float().sum().item()  # noqa: E731
    blended = 0.5 * before + 0.5 * (count(1 / 1.05) - count(1.05)) / (2 * math.log(1.05) * count(1.0))
    expected = theta * math.exp(0.2 / max(0.5, min(50.0, blended)) * max(-1.0, min(1.0, math.log(l0 / K))))
    assert m.score_threshold.item() == pytest.approx(expected, rel=1e-5)


def test_the_threshold_gate_chases_the_scheduled_budget_not_the_final_one():
    m = fitted(activation={**THRESHOLD, "warmup_from": 3 * K, "warmup_steps": 100, "hand_over": {"steps": 1, "decay": 0.5}})
    b = batch()
    first = m.training_step(b)
    assert first.counts["l0"].hard.mean().item() == pytest.approx(3 * K)      # the hand-over selects the scheduled budget
    m.after_optimizer_step()
    theta = m.score_threshold.item()
    l0 = m.training_step(b).counts["l0"].hard.mean().item()
    budget = round(3 * K + (1 / 100) * (K - 3 * K))
    assert (m.score_threshold.item() > theta) == (l0 > budget)               # it moves towards 18 - 0.12, not towards 6


def test_on_a_logged_step_both_gates_report_the_cut_and_the_elasticity():
    for activation in (BATCHTOPK, THRESHOLD):
        m = fitted(activation=activation)
        b = batch()
        assert "cut" not in m.training_step(b).metrics
        m.diagnose = True
        metrics = m.training_step(b).metrics
        assert metrics["cut"] == pytest.approx(scores(m, b).flatten().topk(K * N_TOKENS).values.min().item(), rel=1e-5)
        assert metrics["elasticity"] > 0


# ----------------------------------------------------------------- scoring on a model


def on_model(activation, n_latents=32, seed=0):
    from lsae.config import CLTSection
    from lsae.data.activations import MultiSiteSource
    from lsae.trainables.clt import CrossLayerTranscoder
    from helpers import D_MODEL, tiny_model, tiny_tokens, unsettled

    model, rows = unsettled(tiny_model()), tiny_tokens(16, seed=5)
    section = {"kind": "clt", "n_latents": n_latents, "cross_layer": True, "bias": False, "activation": activation,
               "normalise": {"kind": "mean_norm_sqrt_d", "batches": 1}, "aux": None, "tanh_scale": None, "dead_tokens": 1000}
    torch.manual_seed(seed)
    clt = CrossLayerTranscoder(CLTSection.model_validate(section), n_layers=2, d_in=D_MODEL, d_out=D_MODEL)
    batches = list(MultiSiteSource(model, rows, batch_contexts=8, drop_first_position=True, device="cpu"))
    clt.fit_scales(batches[:1])
    return model, clt, rows, batches


class Exact:
    """Stands in for a transcoder whose reconstruction is the target itself, or nothing."""

    n_layers = 2

    def __init__(self, model, zero=False):
        self.model, self.zero = model, zero

    def reconstruct(self, x_in):
        raise NotImplementedError

    def reconstruct_targets(self, batch):
        y = batch.x_tgt
        return (torch.zeros_like(y) if self.zero else y.clone()), torch.ones(y.shape[0], 2, 3)


def test_the_loss_with_every_mlp_replaced_is_the_models_own_when_the_reconstruction_is_exact():
    from lsae.evaluation.clt import evaluate_clt

    model, clt, rows, _ = on_model({"kind": "cross_layer_topk", "k": 6, "warmup_from": None, "warmup_steps": 0})
    plain = evaluate_clt(model, clt, rows, batch_contexts=8, drop_first_position=True, device="cpu")
    assert "ce_delta" not in plain
    scored = evaluate_clt(model, clt, rows, batch_contexts=8, drop_first_position=True, device="cpu", spliced_loss=True)
    assert scored["ce_delta"] > 0 and scored["kl"] > 0 and scored["fvu"] == plain["fvu"]
    exact = evaluate_clt(model, Exact(model), rows, batch_contexts=8, drop_first_position=True, device="cpu", spliced_loss=True)
    assert exact["ce_delta"] == pytest.approx(0.0, abs=1e-5) and exact["kl"] == pytest.approx(0.0, abs=1e-6)


def test_a_zero_reconstruction_is_the_ablation_of_every_mlp_from_the_second_position_on():
    import numpy as np
    from lsae.evaluation.clt import evaluate_clt

    model, _, rows, _ = on_model({"kind": "cross_layer_topk", "k": 6, "warmup_from": None, "warmup_steps": 0})
    scored = evaluate_clt(model, Exact(model, zero=True), rows, batch_contexts=8, drop_first_position=True, device="cpu", spliced_loss=True)

    def ablate(value, hook):
        value[:, 1:] = 0.0
        return value

    tokens = torch.from_numpy(rows.astype(np.int64))
    with torch.no_grad():
        clean = model(tokens, return_type="loss", loss_per_token=True)[:, 1:].mean().item()
        ablated = model.run_with_hooks(tokens, return_type="loss", loss_per_token=True,
                                       fwd_hooks=[(f"blocks.{layer}.hook_mlp_out", ablate) for layer in range(2)])[:, 1:].mean().item()
    assert scored["ce_clean"] == pytest.approx(clean, rel=1e-5) and scored["ce_spliced"] == pytest.approx(ablated, rel=1e-5)


def test_calibrated_gates_reproduce_batch_selections_counts_latent_by_latent_or_in_total():
    from lsae.evaluation.clt import calibrate_gates

    model, clt, rows, batches = on_model({**BATCHTOPK, "k": 8}, n_latents=32)
    gates = calibrate_gates(clt, batches)
    tokens = sum(b.x_in.shape[0] for b in batches)
    by_batch = sum((clt.reconstruct(b.x_in)[1] != 0).sum(0) for b in batches)           # under the trained selection
    clt.inference_gate = gates["quantile"]
    matched = sum((clt.reconstruct(b.x_in)[1] != 0).sum(0) for b in batches)
    assert (matched - by_batch).abs().max() <= 1 + 0.03 * by_batch.max()                 # each latent fires as often
    assert torch.isinf(gates["quantile"][by_batch == 0]).all()                           # and one that never did, never does
    clt.inference_gate = gates["global"]
    total = sum(int((clt.reconstruct(b.x_in)[1] != 0).sum()) for b in batches)
    assert abs(total / tokens - 8) < 0.02 * 8                                            # the total is the budget
    assert gates["tokens"] == tokens


def test_both_batch_level_arms_train_through_the_loop_and_are_scored_with_every_mlp_replaced(tmp_path):
    import json
    from lsae.run import evaluate_run, execute
    from helpers import tiny_model
    from test_clt_run import clt_cfg

    for name, activation in (("unit-bt", {**BATCHTOPK, "threshold_from_step": 20}),
                             ("unit-thr", {**THRESHOLD, "normalised": {"gain": 0.2}, "hand_over": {"steps": 8}})):
        cfg = clt_cfg(tmp_path, name=name, activation=activation)
        d = cfg.to_dict()
        d["eval"]["spliced_loss"] = True
        final = execute(type(cfg).model_validate(d), model=tiny_model())
        assert final["eval"]["ce_delta"] > 0 and final["eval"]["kl"] > 0
        logged = [json.loads(line) for line in (tmp_path / "runs" / name / "metrics.jsonl").read_text().splitlines()]
        assert all(row["cut"] > 0 for row in logged)
        if name == "unit-thr":
            assert logged[-1]["score_threshold"] != logged[8]["score_threshold"]
            assert abs(final["eval"]["l0"] - K) < 0.35 * K          # held near its budget by the dual step, on unseen rows
        again = evaluate_run(tmp_path / "runs" / name, model=tiny_model())
        assert again["l0"] == pytest.approx(final["eval"]["l0"]) and again["fvu"] == pytest.approx(final["eval"]["fvu"])


def test_the_cross_layer_threshold_ships_the_mean_of_its_log_over_the_last_steps():
    m = fitted(activation={**THRESHOLD, "hand_over": {"steps": 1, "decay": 0.5}, "average_from_step": 2})
    batches = [batch(seed=s) for s in (1, 2, 3, 4)]
    after = []
    for b in batches:
        m.training_step(b)
        m.after_optimizer_step()
        after.append(m.score_threshold.item())
    shipped = math.exp((math.log(after[2]) + math.log(after[3])) / 2)
    assert m.shipped_threshold().item() == pytest.approx(shipped, rel=1e-5) and shipped != pytest.approx(after[3], rel=1e-4)
    s = scores(m, batches[0])
    assert torch.equal(m.reconstruct(batches[0].x_in)[1] != 0, s > m.shipped_threshold())
    m.use_last_value = True
    assert torch.equal(m.reconstruct(batches[0].x_in)[1] != 0, s > m.score_threshold)


def test_calibration_reads_its_batches_one_at_a_time_and_in_pieces_without_changing_the_gates():
    from lsae.evaluation.clt import calibrate_gates

    model, clt, rows, batches = on_model({**BATCHTOPK, "k": 8}, n_latents=32)
    whole = calibrate_gates(clt, batches)

    taken = []

    def one_at_a_time():
        for b in batches:
            taken.append(len(taken))
            yield b

    pieces = calibrate_gates(clt, one_at_a_time(), chunk_tokens=7)     # an iterator, never held as a list; 7 tokens a piece
    assert taken == list(range(len(batches)))
    assert torch.equal(pieces["quantile"], whole["quantile"]) and pieces["global"] == whole["global"] and pieces["tokens"] == whole["tokens"]


def test_the_smoke_config_is_a_full_size_cross_layer_batchtopk_run_of_a_hundred_steps():
    from lsae.config import RunConfig
    from lsae.experiments import crosslayer

    c = crosslayer.smoke_config()
    cfg = RunConfig.model_validate(c)
    real = crosslayer.config("CL-BatchTopK", 10, 42)
    assert cfg.n_steps == 100 and cfg.trainable.n_latents == real["trainable"]["n_latents"] and cfg.data.batch_contexts == real["data"]["batch_contexts"]
    assert cfg.trainable.activation.threshold_from_step < 100 and cfg.run.name == "s5smoke-CL-BatchTopK-k10-s42" and cfg.run.test == "crosslayer-smoke"
