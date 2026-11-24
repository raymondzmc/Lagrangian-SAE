"""Stage A of the plan of 23 Nov: what the mask keeps, the correction taken apart, role transfer; on the tiny model."""
import pytest
import torch

from lsae.config import NeuronMaskSection
from lsae.experiments import usefulness as U
from lsae.trainables.mask import NeuronMask

from helpers import tiny_model, tiny_tokens, unsettled
from test_mask import thresholds, tokens

ROWS = tiny_tokens(32, seed=9)


def corrected(model, form="recon_skip", k=8):
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "correction": form,
                                                "train": "correction", "mask": {"kind": "topk_layer", "k": [k, k]}})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        if hasattr(m, "correction_weight"):
            m.correction_weight.add_(0.05 * torch.randn(m.correction_weight.shape, generator=g))
        m.correction_recon.add_(0.05 * torch.randn(m.correction_recon.shape, generator=g))
    return m


def test_swap_sets_split_every_kept_pair_into_shared_mask_only_and_top_k_only():
    model = unsettled(tiny_model())
    m = thresholds(model, active=16.0)
    r = U.swap_sets(model, m, [8, 8], ROWS, 8, 1)
    for layer in r["layers"]:
        assert layer["shared"] + layer["mask_only"] == pytest.approx(layer["mask_kept"])
        assert layer["shared"] + layer["topk_only"] == pytest.approx(8.0)
    assert r["kl"]["shared_only"] >= max(r["kl"]["mask"], 0) - 1e-6 or r["kl"]["shared_only"] > 0
    assert set(r["kl"]) == {"shared_only", "mask", "topk"} and set(r["magnitude"]) == {"shared", "mask_only", "topk_only"}
    assert 0 <= r["mask_only_top_1pct_neurons_share"] <= 1


def test_swap_sets_of_a_mask_against_itself_has_nothing_one_sided():
    model = unsettled(tiny_model())
    section = NeuronMaskSection.model_validate({"kind": "neuron_mask", "calibration_batches": 2, "mask": {"kind": "topk_layer", "k": [8, 8]}})
    m = NeuronMask(section, model, first_position=1)
    m.prepare([tokens(seed=0), tokens(seed=1)])
    r = U.swap_sets(model, m, [8, 8], ROWS, 8, 1)
    assert all(layer["mask_only"] == 0 and layer["topk_only"] == 0 for layer in r["layers"])
    assert r["kl"]["shared_only"] == pytest.approx(r["kl"]["mask"], abs=1e-6) == pytest.approx(r["kl"]["topk"], abs=1e-6)


def test_the_correction_apart_reports_the_bypass_share_and_the_kl_without_it():
    model = unsettled(tiny_model())
    r = U.correction_apart(model, corrected(model), ROWS, 8, 1)
    assert len(r["bypass_share"]) == 2 and all(0 < s < 1 for s in r["bypass_share"])
    assert r["kl_bypass_off"] != r["kl"] and len(r["direction_cosine"]) == 2 and all(-1 <= c <= 1 for c in r["direction_cosine"])
    remix = U.correction_apart(model, corrected(model, "recon"), ROWS, 8, 1)
    assert all(s == 0 for s in remix["bypass_share"]) and remix["kl_bypass_off"] == pytest.approx(remix["kl"])


def test_role_transfer_is_perfect_for_a_mask_that_keeps_everything_and_lower_for_one_that_does_not():
    model = unsettled(tiny_model())
    everything = thresholds(model)
    with torch.no_grad():
        everything.threshold.fill_(0.0)
    full = U.role_transfer(model, everything, ROWS[:16], 8, 1, n_neurons=6, seed=0)
    assert full["direction_agreement"] == pytest.approx(1.0, abs=1e-4) and full["neurons"] == 6
    sparse = U.role_transfer(model, thresholds(model, active=8.0), ROWS[:16], 8, 1, n_neurons=6, seed=0)
    assert sparse["direction_agreement"] < 0.999 and -1 <= sparse["size_rank_agreement"] <= 1


def test_role_transfer_runs_with_a_correction():
    model = unsettled(tiny_model())
    r = U.role_transfer(model, corrected(model), ROWS[:16], 8, 1, n_neurons=4, seed=0)
    assert -1 <= r["direction_agreement"] <= 1
