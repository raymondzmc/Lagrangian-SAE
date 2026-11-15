"""Evaluation on cases where the right answer is known without training anything."""

import numpy as np
import pytest
import torch

from lsae.config import SiteSection
from lsae.data.activations import ActivationSource
from lsae.evaluation.metrics import evaluate, solve_gate_scale

from helpers import N_CTX, tiny_model, tiny_tokens

SAE_SITE = SiteSection(input="blocks.1.hook_resid_pre", target="blocks.1.hook_resid_pre")
TRANSCODER_SITE = SiteSection(input="blocks.1.ln2.hook_normalized", target="blocks.1.hook_mlp_out")
N_UNITS = 5


class Identity:
    def reconstruct(self, x):
        return x.clone(), torch.ones(x.shape[0], N_UNITS)


class Zero:
    def reconstruct(self, x):
        return torch.zeros_like(x), torch.zeros(x.shape[0], N_UNITS)


class Constant:
    def __init__(self, vector):
        self.vector = vector

    def reconstruct(self, x):
        return self.vector.expand_as(x).clone(), torch.zeros(x.shape[0], N_UNITS)


class Patterned:
    """Unit 0 always fires, unit 1 never, unit 2 on every 20th token, units 3-4 on every 4th."""

    def __init__(self):
        self.seen = 0

    def reconstruct(self, x):
        index = torch.arange(self.seen, self.seen + x.shape[0])
        self.seen += x.shape[0]
        acts = torch.zeros(x.shape[0], N_UNITS)
        acts[:, 0] = 1.0
        acts[index % 20 == 0, 2] = 1.0
        acts[index % 4 == 0, 3:] = 1.0
        return x.clone(), acts


def run(reconstructor, site=SAE_SITE, drop_first=True, spliced=True, contexts=16):
    return evaluate(tiny_model(), reconstructor, tiny_tokens()[:contexts], site, batch_contexts=4,
                    drop_first_position=drop_first, spliced_loss=spliced, device="cpu")


def targets(site=SAE_SITE, contexts=16):
    source = ActivationSource(tiny_model(), site, tiny_tokens()[:contexts], batch_contexts=4,
                              drop_first_position=True, device="cpu")
    return torch.cat([b.x_tgt for b in source])


def test_a_perfect_reconstruction_explains_everything_and_costs_no_loss():
    out = run(Identity())
    assert out["explained_variance"] == pytest.approx(1.0)
    assert out["mse"] == pytest.approx(0.0, abs=1e-12)
    assert out["ce_spliced"] == pytest.approx(out["ce_clean"], abs=1e-5)
    assert out["ce_recovered"] == pytest.approx(1.0, abs=1e-4)
    assert out["ce_delta"] == pytest.approx(0.0, abs=1e-5)


def test_predicting_the_dataset_mean_explains_nothing():
    y = targets()
    out = run(Constant(y.mean(0)))
    assert out["explained_variance"] == pytest.approx(0.0, abs=1e-5)
    assert out["fvu"] == pytest.approx(1.0, abs=1e-5)


def test_explained_variance_is_a_ratio_of_sums_around_the_dataset_mean():
    # 1 - sum ||y - y_hat||^2 / sum ||y - mean(y)||^2, with y_hat = 0
    y = targets()
    expected = 1.0 - (y.pow(2).sum() / (y - y.mean(0)).pow(2).sum()).item()
    assert run(Zero())["explained_variance"] == pytest.approx(expected, rel=1e-5)


def test_a_zero_reconstruction_is_the_zero_ablation():
    out = run(Zero())
    assert out["ce_spliced"] == pytest.approx(out["ce_zero"], abs=1e-6)
    assert out["ce_recovered"] == pytest.approx(0.0, abs=1e-5)
    assert out["ce_zero"] != pytest.approx(out["ce_clean"], abs=1e-3)


def test_for_a_transcoder_the_target_site_is_what_gets_replaced():
    out = run(Zero(), site=TRANSCODER_SITE)
    assert out["ce_spliced"] == pytest.approx(out["ce_zero"], abs=1e-6)
    y = targets(site=TRANSCODER_SITE)
    expected = 1.0 - (y.pow(2).sum() / (y - y.mean(0)).pow(2).sum()).item()
    assert out["explained_variance"] == pytest.approx(expected, rel=1e-5)


def test_the_first_position_is_left_out_when_configured():
    assert run(Identity(), drop_first=True)["tokens"] == 16 * (N_CTX - 1)
    assert run(Identity(), drop_first=False)["tokens"] == 16 * N_CTX


def test_l0_and_firing_frequencies_come_from_the_activations():
    out = run(Patterned())
    n = out["tokens"]
    every_20th, every_4th = len(range(0, n, 20)), len(range(0, n, 4))
    assert out["l0"] == pytest.approx((n + every_20th + 2 * every_4th) / n)
    assert out["dead_frac"] == pytest.approx(1 / N_UNITS)   # unit 1 never fires
    assert out["dense_frac"] == pytest.approx(3 / N_UNITS)  # units 0, 3, 4 fire on more than 10%
    hist = out["frequency_histogram"]
    assert sum(hist["counts"]) == 4                       # every unit that fired, once
    assert len(hist["log10_edges"]) == len(hist["counts"]) + 1


def test_spliced_loss_can_be_switched_off():
    out = run(Identity(), spliced=False)
    assert "ce_spliced" not in out and "explained_variance" in out


# ------------------------------------------------- divergence from the model, and a count matched after training


def test_a_perfect_reconstruction_has_no_divergence_from_the_model():
    assert run(Identity())["kl"] == pytest.approx(0.0, abs=1e-6)


def test_the_divergence_is_from_the_models_next_token_distribution_to_the_spliced_one_per_position():
    model, tokens = tiny_model(), torch.from_numpy(tiny_tokens()[:16].astype(np.int64))

    def ablate(value, hook):
        value[:, 1:] = 0.0
        return value

    with torch.no_grad():
        clean = model(tokens).log_softmax(-1)
        spliced = model.run_with_hooks(tokens, fwd_hooks=[(SAE_SITE.target, ablate)]).log_softmax(-1)
    expected = (clean.exp() * (clean - spliced)).sum(-1)[:, 1:].mean().item()   # every position that was replaced
    out = run(Zero())
    assert expected > 1e-3 and out["kl"] == pytest.approx(expected, rel=1e-4)


def test_without_the_spliced_loss_there_is_no_divergence_either():
    assert "kl" not in run(Identity(), spliced=False)


class Gated:
    """Keeps what exceeds one threshold times ``gate_scale``; the count falls as the scale rises."""

    def __init__(self, threshold):
        self.threshold, self.gate_scale = threshold, 1.0

    def inference_count(self, x):
        return float((x.abs() > self.threshold * self.gate_scale).sum())


def test_the_gates_scale_is_solved_so_that_the_count_meets_its_target():
    x = targets()
    batches = list(x.split(40))
    gate = Gated(threshold=x.abs().median().item())
    as_trained = gate.inference_count(x) / x.shape[0]
    target = 0.37 * as_trained
    solved = solve_gate_scale(gate, batches, target, tolerance=0.01)
    assert solved["l0"] == pytest.approx(target, rel=0.01) and solved["gate_scale"] > 1
    assert solved["l0"] == pytest.approx(Gated(gate.threshold * solved["gate_scale"]).inference_count(x) / x.shape[0])
    assert gate.gate_scale == 1.0   # the gate is handed back as it was
    assert solve_gate_scale(gate, batches, 1.9 * as_trained, tolerance=0.01)["gate_scale"] < 1


def test_a_gate_without_a_scale_that_moves_its_count_is_refused():
    class Fixed(Gated):
        def inference_count(self, x):
            return 3.0 * x.shape[0]

    with pytest.raises(ValueError, match="scale"):
        solve_gate_scale(Fixed(1.0), list(targets().split(40)), 2.0, tolerance=0.01)
