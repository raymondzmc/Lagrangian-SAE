"""Components C and D of the plan of 2026-11-14: the hybrid gate, and a fine-tune against the model's own output."""

import copy
import math

import numpy as np
import pytest
import torch

from lsae.config import DictionarySection, SiteSection
from lsae.objectives.estimators import step as step_estimator
from lsae.run import execute, load_run
from lsae.trainables.base import Batch
from lsae.trainables.dictionary import Dictionary

from conftest import BASE_CONFIG
from helpers import D_MODEL, N_CTX, tiny_model, tiny_tokens
from test_dictionary import batch, direct_elasticity, make
from test_training import make_cfg, rows

SITE = SiteSection(input="blocks.1.hook_resid_pre", target="blocks.1.hook_resid_pre")
HYBRID = {"kind": "hybrid", "k": 5, "bandwidth": 0.3, "initial_threshold": 0.3, "normalised": {"gain": 0.2, "elasticity_decay": 0.0}}


# ------------------------------------------------------------------------------------ the hybrid gate (C)


def spread(m):
    """Thresholds that differ by latent, as a trained dictionary's do."""
    with torch.no_grad():
        m.threshold0.mul_(torch.linspace(0.5, 1.5, m.n))
    return m


def test_the_hybrid_gate_starts_as_the_thresholds_it_was_given():
    m = spread(make(activation=HYBRID, calibration=None))
    b = batch()
    m.fit_scales([b])
    out = m.training_step(b)
    assert torch.equal(out.acts != 0, m._pre(b.x_in) > m.threshold0) and float(m.log_scale) != 0   # the dual step has run
    assert torch.count_nonzero(m.delta) == 0 and m.delta.requires_grad
    _, acts = m.reconstruct(b.x_in)
    assert torch.equal(acts != 0, m._pre(b.x_in) > m.threshold0 * math.exp(float(m.log_scale)))


def test_the_common_scale_takes_the_normalised_dual_step_on_the_count_under_the_full_gate():
    m = spread(make(activation=HYBRID, calibration=None))
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    z = m._pre(b.x_in)
    count = lambda s: (z > s * m.threshold0).float().sum().item() / z.shape[0]  # noqa: E731
    elasticity = (count(1 / 1.05) - count(1.05)) / (2 * math.log(1.05) * count(1.0))
    l0 = m.training_step(b).counts["l0"].hard.mean().item()
    assert l0 == pytest.approx(count(1.0))
    expected = 0.2 / max(0.5, min(50.0, elasticity)) * max(-1.0, min(1.0, math.log(l0 / 5)))
    assert float(m.log_scale) == pytest.approx(expected, rel=1e-4)


def test_the_offsets_gradient_is_projected_so_that_a_step_cannot_raise_the_count():
    m = spread(make(activation=HYBRID, calibration=None))
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    out = m.training_step(b)
    out.task_loss.backward()
    g = m.delta.grad.clone()
    theta = (m.threshold0 * torch.exp(m.delta)).detach().requires_grad_(True)   # the scale was 1 when the step was taken
    count = step_estimator(m._pre(b.x_in).detach(), theta, 0.3).sum(-1).mean()
    c = torch.autograd.grad(count, theta)[0] * theta.detach()   # d count / d delta
    m.before_optimizer_step()
    multiplier = max(0.0, -float(g @ c) / float(c @ c))
    assert torch.allclose(m.delta.grad, g + multiplier * c, rtol=1e-4, atol=1e-8)
    assert float(m.delta.grad @ c) >= -1e-6 * float(c.norm() * g.norm())   # descent along it does not add activations
    assert m.last_gate_multiplier == pytest.approx(multiplier, rel=1e-4)
    assert m.log_state()["gate_multiplier"] == m.last_gate_multiplier


def test_a_gradient_that_would_lower_the_count_is_left_alone():
    m = spread(make(activation=HYBRID, calibration=None))
    b = batch(n_tokens=2000)
    m.fit_scales([b])
    out = m.training_step(b)
    (-out.counts["l0"].ste.mean()).backward()   # a loss that falls as the count rises: descent on it adds activations
    raising = m.delta.grad.clone()
    m.before_optimizer_step()
    assert m.last_gate_multiplier > 0 and float(m.delta.grad.abs().max()) < 1e-6 * float(raising.abs().max())   # all of it removed
    m.zero_grad()
    out = m.training_step(b)
    out.counts["l0"].ste.mean().backward()      # descent on the count itself only removes activations
    lowering = m.delta.grad.clone()
    m.before_optimizer_step()
    assert m.last_gate_multiplier == 0.0 and torch.equal(m.delta.grad, lowering)


def test_after_a_step_the_offsets_mean_is_moved_into_the_common_scale_and_the_thresholds_are_unchanged():
    m = spread(make(activation=HYBRID, calibration=None))
    b = batch()
    m.fit_scales([b])
    with torch.no_grad():
        m.delta.copy_(torch.linspace(-0.2, 0.5, m.n))
        m.log_scale.fill_(0.1)
    before = m.inference_gate().clone()
    m.after_optimizer_step()
    assert float(m.delta.mean()) == pytest.approx(0.0, abs=1e-7) and float(m.log_scale) == pytest.approx(0.1 + 0.15, rel=1e-5)
    assert torch.allclose(m.inference_gate(), before, rtol=1e-5)


def _steps(m, batches, lr=1e-2):
    optimizer = torch.optim.Adam([p for p in m.parameters() if p.requires_grad], lr=lr)
    for b in batches:
        out = m.training_step(b)
        optimizer.zero_grad()
        (out.task_loss + out.aux_loss).backward()
        m.before_optimizer_step()
        optimizer.step()
        m.after_optimizer_step()
    return m


def test_with_the_offsets_frozen_the_run_is_bit_identical_to_thresholds_frozen_up_to_the_common_scale():
    batches = [batch(seed=s) for s in (1, 2, 3, 4)]
    frozen = spread(make(activation={**HYBRID, "free": False}, calibration=None))
    frozen.fit_scales(batches[:1])
    assert not frozen.delta.requires_grad
    _steps(frozen, batches)

    # the same thing written out: a jumprelu dictionary whose thresholds are set, not trained, to scale * theta0,
    # with the scale moved by the normalised step on its own count
    plain = make(activation={"kind": "jumprelu", "bandwidth": 0.3, "initial_threshold": 0.3}, calibration=None)
    theta0 = plain.threshold.detach().clone() * torch.linspace(0.5, 1.5, plain.n)
    plain.threshold.requires_grad_(False)
    plain.fit_scales(batches[:1])
    optimizer = torch.optim.Adam([p for p in plain.parameters() if p.requires_grad], lr=1e-2)
    log_scale = torch.tensor(0.0)   # single precision, as the dictionary keeps it
    for b in batches:
        with torch.no_grad():
            plain.threshold.copy_(theta0 * math.exp(float(log_scale)))
        out = plain.training_step(b)
        elasticity = float(torch.tensor(direct_elasticity_per_latent(plain, b)))
        l0 = out.counts["l0"].hard.mean().item()
        log_scale.add_(0.2 / max(0.5, min(50.0, elasticity)) * max(-1.0, min(1.0, math.log(l0 / 5))))
        optimizer.zero_grad()
        (out.task_loss + out.aux_loss).backward()
        optimizer.step()
        plain.after_optimizer_step()
    for name in ("W_enc", "W_dec", "b_enc", "b_dec"):
        assert torch.equal(getattr(frozen, name), getattr(plain, name)), name
    assert float(frozen.log_scale) == float(log_scale) != 0.0


def direct_elasticity_per_latent(m, b, probe=1.05):
    z = m._pre(b.x_in)
    count = lambda s: (z > s * m.threshold).float().sum().item()  # noqa: E731
    return (count(1 / probe) - count(probe)) / (2 * math.log(probe) * count(1.0))


def test_free_offsets_move_and_frozen_ones_do_not():
    batches = [batch(seed=s) for s in (1, 2, 3)]
    free = spread(make(activation=HYBRID, calibration=None))
    free.fit_scales(batches[:1])
    _steps(free, batches)
    assert torch.count_nonzero(free.delta) > 0 and float(free.delta.mean()) == pytest.approx(0.0, abs=1e-6)


def test_a_hybrid_gate_takes_its_thresholds_from_a_jumprelu_dictionarys_state():
    source = make(activation={"kind": "jumprelu", "bandwidth": 0.3, "initial_threshold": 0.3}, calibration=None)
    b = batch()
    source.fit_scales([b])
    with torch.no_grad():
        source.threshold.mul_(torch.linspace(0.5, 1.5, source.n))
        source.W_enc.add_(0.01)
    m = make(activation=HYBRID, calibration=None, seed=7)
    m.load_from(source.state_dict())
    assert torch.equal(m.threshold0, source.threshold) and torch.equal(m.W_enc, source.W_enc) and bool(m.scales_fitted)
    assert torch.count_nonzero(m.delta) == 0 and float(m.log_scale) == 0.0
    same = make(activation={"kind": "jumprelu", "bandwidth": 0.3, "initial_threshold": 0.3}, calibration=None, seed=7)
    same.load_from(source.state_dict())
    assert torch.equal(same.threshold, source.threshold)
    with pytest.raises(ValueError, match="cannot start"):
        make(activation={"kind": "topk", "k": 5}, calibration=None).load_from({**source.state_dict(), "stray": torch.zeros(1)})


# ------------------------------------------------------------------- the fine-tune against the model (D)

TOPK = {"kind": "topk", "k": 4}


def site_batch(model, tokens):
    from lsae.data.activations import read_site

    x, _ = read_site(model, SITE, tokens)
    flat = x[:, 1:].reshape(-1, x.shape[-1])
    return Batch(x_in=flat, x_tgt=flat, tokens=tokens)


def kl_of(model, tokens, replacement):
    def splice(value, hook):
        return torch.cat([value[:, :1], replacement], dim=1)

    clean = model(tokens).log_softmax(-1).detach()
    spliced = model.run_with_hooks(tokens, fwd_hooks=[(SITE.target, splice)]).log_softmax(-1)
    return (clean.exp() * (clean - spliced)).sum(-1)[:, 1:].mean()


def twin(divergence, d=D_MODEL):
    section = copy.deepcopy(BASE_CONFIG["trainable"])
    section.update(activation=TOPK, calibration=None, divergence=divergence)
    torch.manual_seed(0)
    return Dictionary(DictionarySection.model_validate(section), d_in=d, d_out=d)


def test_the_fine_tune_loss_is_half_the_error_plus_the_divergence_rescaled_to_the_errors_size():
    model, tokens = tiny_model(), torch.from_numpy(tiny_tokens()[:4].astype(np.int64))
    b = site_batch(model, tokens)
    plain, tuned = twin(None), twin({"kind": "balanced_kl"})
    for m in (plain, tuned):
        m.fit_scales([b])
    tuned.attach_model(model, SITE, first=1)
    reference = plain.training_step(b)
    out = tuned.training_step(b)
    y_hat, _ = plain.reconstruct(b.x_in)    # a top-k gate is the same in training and at inference
    kl = kl_of(model, tokens, y_hat.reshape(4, N_CTX - 1, D_MODEL))
    assert out.metrics["kl"] == pytest.approx(kl.item(), rel=1e-4) and kl.item() > 1e-4
    assert out.metrics["error_loss"] == pytest.approx(reference.task_loss.item(), rel=1e-5)
    assert out.task_loss.item() == pytest.approx(reference.task_loss.item(), rel=1e-5)   # 0.5 * (e + (e / kl) * kl)

    # its gradient is half the error's plus half the divergence's times the detached ratio
    reference.task_loss.backward()
    out.task_loss.backward()
    alpha = reference.task_loss.item() / (kl.item() + 1e-8)
    implied = (2 * tuned.W_dec.grad - plain.W_dec.grad) / alpha
    probe = plain.W_dec.detach().clone().requires_grad_(True)
    acts = plain.reconstruct(b.x_in)[1]
    y_hat = acts @ torch.nn.functional.normalize(probe, dim=1) + plain.b_dec.detach()
    direct = kl_of(model, tokens, (y_hat * plain.out_scale).reshape(4, N_CTX - 1, D_MODEL))
    expected = torch.autograd.grad(direct, probe)[0]
    assert float(expected.abs().max()) > 0 and torch.allclose(implied, expected, rtol=5e-3, atol=1e-3 * float(expected.abs().max()))


def test_a_fine_tune_without_tokens_or_a_model_is_refused():
    model, tokens = tiny_model(), torch.from_numpy(tiny_tokens()[:4].astype(np.int64))
    b = site_batch(model, tokens)
    m = twin({"kind": "balanced_kl"})
    m.fit_scales([b])
    with pytest.raises(RuntimeError, match="model"):
        m.training_step(b)
    m.attach_model(model, SITE, first=1)
    with pytest.raises(RuntimeError, match="tokens"):
        m.training_step(Batch(x_in=b.x_in, x_tgt=b.x_tgt))


BATCHTOPK = {"kind": "batchtopk", "k": 4, "threshold_momentum": 0.9, "threshold_start_step": 0}
FIRST = {"trainable__activation": BATCHTOPK, "trainable__calibration": None, "objective__terms": []}


def test_a_run_can_start_from_another_runs_checkpoint_and_keeps_its_scales(tmp_path):
    execute(make_cfg(tmp_path, name="unit-first", **FIRST), model=tiny_model())
    first = load_run(tmp_path / "runs" / "unit-first", tiny_model())[3]
    second = {**FIRST, "run__init_from": str(tmp_path / "runs" / "unit-first"), "optim__lr": 0.0, "data__order_seed": 5}
    execute(make_cfg(tmp_path, name="unit-second", **second), model=tiny_model())
    again = load_run(tmp_path / "runs" / "unit-second", tiny_model())[3]
    for name in ("W_enc", "b_enc", "b_dec", "in_scale", "out_scale"):
        assert torch.equal(getattr(again, name), getattr(first, name)), name
    assert torch.allclose(again.W_dec, first.W_dec, atol=1e-6)   # its rows are set back to unit norm after every step
    assert int(again.steps) == 2 * int(first.steps)


def test_a_fine_tune_run_trains_against_the_model_at_a_constant_rate_and_logs_the_divergence(tmp_path):
    execute(make_cfg(tmp_path, name="unit-first", **FIRST), model=tiny_model())
    edits = {**FIRST, "run__init_from": str(tmp_path / "runs" / "unit-first"), "trainable__divergence": {"kind": "balanced_kl"},
             "optim__schedule": "constant", "optim__lr": 1e-3, "optim__warmup_steps": 0, "log__every_steps": 1}
    final = execute(make_cfg(tmp_path, name="unit-tuned", **edits), model=tiny_model())
    logged = rows(tmp_path, "unit-tuned")
    assert all(row["lr"] == 1e-3 for row in logged) and all(row["kl"] > 0 for row in logged)
    assert all(row["task_loss"] == pytest.approx(row["error_loss"], rel=1e-4) for row in logged)
    first = load_run(tmp_path / "runs" / "unit-first", tiny_model())[3]
    tuned = load_run(tmp_path / "runs" / "unit-tuned", tiny_model())[3]
    assert not torch.equal(tuned.W_dec, first.W_dec) and torch.equal(tuned.out_scale, first.out_scale)
    assert final["eval"]["kl"] > 0


def test_a_hybrid_run_from_a_jumprelu_checkpoint_frees_or_freezes_its_offsets(tmp_path):
    jump = {"trainable__calibration": None}   # the base config: a jumprelu dictionary under the paper's multiplier
    execute(make_cfg(tmp_path, name="unit-first", **jump), model=tiny_model())
    first = load_run(tmp_path / "runs" / "unit-first", tiny_model())[3]
    for name, free in (("unit-free", True), ("unit-frozen", False)):
        edits = {"trainable__calibration": None, "objective__terms": [], "run__init_from": str(tmp_path / "runs" / "unit-first"),
                 "trainable__activation": {"kind": "hybrid", "k": 4, "bandwidth": 0.03, "initial_threshold": 0.001,
                                           "normalised": {"gain": 0.2}, "free": free},
                 "trainable__divergence": {"kind": "balanced_kl"}, "optim__schedule": "constant", "optim__warmup_steps": 0,
                 "log__every_steps": 1}
        execute(make_cfg(tmp_path, name=name, **edits), model=tiny_model())
        tuned = load_run(tmp_path / "runs" / name, tiny_model())[3]
        assert torch.equal(tuned.threshold0, first.threshold.detach())
        assert (torch.count_nonzero(tuned.delta) > 0) == free
        logged = rows(tmp_path, name)
        assert all("gate_scale" in row and "elasticity" in row for row in logged)
        assert ("gate_multiplier" in logged[0]) == free


def test_token_files_are_joined_end_to_end_and_the_result_names_its_parts(tmp_path):
    from lsae.data.tokens import TokenStore, join_token_files, save_token_file

    a = save_token_file(tmp_path / "a.npy", tiny_tokens(6, seed=1), source={})
    b = save_token_file(tmp_path / "b.npy", tiny_tokens(4, seed=2), source={})
    manifest = join_token_files([tmp_path / "a.npy", tmp_path / "b.npy"], tmp_path / "joined.npy")
    joined = TokenStore(tmp_path / "joined.npy")
    assert manifest["contexts"] == 10 and joined.sha256() == manifest["sha256"]
    assert np.array_equal(joined.rows((0, 6)), tiny_tokens(6, seed=1)) and np.array_equal(joined.rows((6, 10)), tiny_tokens(4, seed=2))
    assert manifest["source"]["joined"] == [{"file": "a.npy", "sha256": a["sha256"], "rows": [0, 6]},
                                            {"file": "b.npy", "sha256": b["sha256"], "rows": [6, 10]}]


def test_the_hybrid_gates_shipped_scale_is_the_mean_of_its_log_over_the_last_steps():
    m = spread(make(activation={**HYBRID, "average_from_step": 1}, calibration=None))
    batches = [batch(seed=s) for s in (1, 2, 3)]
    m.fit_scales(batches[:1])
    logs = []
    for b in batches:
        m.training_step(b)
        m.after_optimizer_step()
        logs.append(float(m.log_scale))
    mean = (logs[1] + logs[2]) / 2
    expected = m.threshold0 * math.exp(mean) * torch.exp(m.delta.detach())
    assert torch.allclose(m.inference_gate(), expected, rtol=1e-5) and abs(mean - logs[2]) > 1e-6
    z = m._pre(batches[0].x_in)
    assert torch.equal(m.reconstruct(batches[0].x_in)[1] != 0, z > m.inference_gate())
    m.use_last_value = True
    assert torch.allclose(m.inference_gate(), m.threshold0 * math.exp(logs[2]) * torch.exp(m.delta.detach()), rtol=1e-5)


def test_a_hybrid_gate_that_ships_an_averaged_scale_still_starts_from_a_jumprelu_checkpoint():
    source = make(activation={"kind": "jumprelu", "bandwidth": 0.3, "initial_threshold": 0.3,
                              "warm_start": {"k": 5, "steps": 1, "threshold_momentum": 0.9}}, calibration=None)
    b = batch()
    source.fit_scales([b])
    source.training_step(b)
    source.after_optimizer_step()          # as the base runs are: a warm start behind them, a running threshold in the state
    m = make(activation={**HYBRID, "average_from_step": 3}, calibration=None, seed=7)
    m.load_from(source.state_dict())
    assert torch.equal(m.threshold0, source.threshold) and int(m.steps) == 1 and int(m.log_gate_count) == 0
