"""Stage 1's reads of a trained dictionary: the cut's noise, the gate's elasticity, and the price per latent."""

import math

import numpy as np
import pytest
import torch

from lsae.config import SiteSection
from lsae.evaluation.reads import ce_gradient, gate_statistics, price_per_latent, rank_correlation

from helpers import D_MODEL, N_CTX, tiny_model, tiny_tokens
from test_dictionary import BATCHTOPK, GLOBAL, batch, direct_elasticity, exact_cut, make

SITE = SiteSection(input="blocks.1.hook_resid_pre", target="blocks.1.hook_resid_pre")


def test_the_cuts_noise_is_the_spread_of_the_exact_cut_over_batches_relative_to_its_mean():
    m = make(activation=BATCHTOPK, calibration=None)
    batches = [batch(seed=s) for s in range(1, 9)]
    m.fit_scales(batches[:1])
    m.training_step(batches[0])   # gives it a running threshold to gate with
    cuts = torch.tensor([exact_cut(m, b) for b in batches])
    out = gate_statistics(m, [b.x_in for b in batches], k=5)
    assert out["batches"] == 8 and out["tokens_per_batch"] == 200
    assert out["cut_mean"] == pytest.approx(cuts.mean().item(), rel=1e-5)
    assert out["cut_cv"] == pytest.approx((cuts.std() / cuts.mean()).item(), rel=1e-4)
    assert out["cut_log_sd"] == pytest.approx(cuts.log().std().item(), rel=1e-4)


def test_the_elasticity_is_read_at_each_batchs_cut_and_at_the_gate_the_dictionary_uses():
    m = make(activation=GLOBAL, calibration=None)
    batches = [batch(n_tokens=1000, seed=s) for s in (1, 2, 3)]
    m.fit_scales(batches[:1])
    out = gate_statistics(m, [b.x_in for b in batches], k=5)
    at_cut = [direct_elasticity(m, b, exact_cut(m, b)) for b in batches]
    at_gate = [direct_elasticity(m, b, 0.05) for b in batches]
    assert out["elasticity_at_cut"] == pytest.approx(sum(at_cut) / 3, rel=1e-4)
    assert out["elasticity_at_gate"] == pytest.approx(sum(at_gate) / 3, rel=1e-4)
    assert out["gate"] == pytest.approx(0.05) and out["l0_at_gate"] > 5


def test_the_loss_gradient_at_the_site_matches_a_finite_difference_and_is_zero_at_the_last_position():
    model = tiny_model()
    tokens = torch.from_numpy(tiny_tokens()[:2].astype(np.int64))
    gradient = ce_gradient(model, tokens, SITE.target, first=1)
    assert gradient.shape == (2, N_CTX, D_MODEL) and torch.count_nonzero(gradient[:, -1]) == 0
    direction = torch.nn.functional.normalize(torch.randn(D_MODEL, generator=torch.Generator().manual_seed(0)), dim=0)

    def loss_with(shift):
        def nudge(value, hook):
            value[0, 4] += shift * direction
            return value
        with torch.no_grad():
            loss = model.run_with_hooks(tokens, return_type="loss", loss_per_token=True, fwd_hooks=[(SITE.target, nudge)])
        return loss[:, 1:].double().sum().item()

    slope = (loss_with(1e-2) - loss_with(-1e-2)) / 2e-2
    assert slope == pytest.approx((gradient[0, 4] @ direction).item(), rel=2e-2, abs=1e-5)


class Fires:
    """Latent 0 fires on every token, latent 1 on every third, latent 2 never, latent 3 on the first token only."""

    def __init__(self):
        self.seen = 0

    def reconstruct(self, x):
        index = torch.arange(self.seen, self.seen + x.shape[0])
        self.seen += x.shape[0]
        acts = torch.zeros(x.shape[0], 4)
        acts[:, 0] = 2.0
        acts[index % 3 == 0, 1] = 0.5
        acts[index == 0, 3] = 1.0
        return x.clone(), acts


def test_the_price_of_a_latent_is_its_mean_squared_loss_gradient_along_its_direction_where_it_fires():
    model, tokens = tiny_model(), tiny_tokens()[:8]
    directions = torch.nn.functional.normalize(torch.randn(4, D_MODEL, generator=torch.Generator().manual_seed(3)), dim=1)
    out = price_per_latent(model, Fires(), directions, tokens, SITE, batch_contexts=4, drop_first_position=True,
                           device="cpu", min_fires=2)
    # by hand: positions 1 .. N_CTX - 2 of every context (the first is dropped, the last has no loss after it)
    gradient = torch.cat([ce_gradient(model, torch.from_numpy(tokens[i:i + 4].astype(np.int64)), SITE.target, first=1)
                          for i in (0, 4)])[:, 1:-1].reshape(-1, D_MODEL)
    squared = (gradient @ directions.T).pow(2)
    index = torch.arange(squared.shape[0])
    assert out["tokens"] == 8 * (N_CTX - 2) == squared.shape[0]
    assert out["price"][0] == pytest.approx(squared[:, 0].mean().item(), rel=1e-4)
    assert out["price"][1] == pytest.approx(squared[index % 3 == 0, 1].mean().item(), rel=1e-4)
    assert out["price"][2] is None and out["price"][3] is None      # never fired; fired once, under min_fires
    assert out["live"] == 2 and out["firing_rate"][1] == pytest.approx(len(range(0, squared.shape[0], 3)) / squared.shape[0])
    assert out["mean_activation"][:2] == [pytest.approx(2.0), pytest.approx(0.5)]
    low, high = sorted(p for p in out["price"] if p is not None)
    assert out["p10"] == pytest.approx(low + 0.1 * (high - low), rel=1e-4) and out["p90_over_p10"] == pytest.approx(out["p90"] / out["p10"])


def test_rank_correlation_is_one_for_any_increasing_relation_and_minus_one_for_a_decreasing_one():
    x = [0.1, 3.0, 2.0, 10.0, 7.0]
    assert rank_correlation(x, [math.exp(v) for v in x]) == pytest.approx(1.0)
    assert rank_correlation(x, [-v ** 3 for v in x]) == pytest.approx(-1.0)
    assert abs(rank_correlation(x, [1.0, 5.0, 2.0, 3.0, 4.0])) < 1


# --------------------------------------------------------------------------- from a finished run's checkpoint


def test_a_finished_runs_checkpoint_is_read_for_its_gate_at_several_batch_sizes_and_for_its_prices(tmp_path):
    import json

    from lsae.evaluation.reads import read_gate, read_price
    from lsae.run import execute
    from test_training import make_cfg

    cfg = make_cfg(tmp_path, trainable__activation={"kind": "batchtopk", "k": 4, "threshold_momentum": 0.9, "threshold_start_step": 0},
                   trainable__calibration=None, objective__terms=[])
    execute(cfg, model=tiny_model())
    run_dir = tmp_path / "runs" / "unit-A"
    gate = read_gate(run_dir, tiny_model(), batch_sizes=(2, 4), max_batches=3)
    assert json.loads((run_dir / "read-gate.json").read_text()) == gate
    assert gate["k"] == 4 and gate["split"] == "val" and set(gate["by_batch_contexts"]) == {"2", "4"}
    assert gate["by_batch_contexts"]["2"]["batches"] == 3 and gate["by_batch_contexts"]["4"]["batches"] == 2   # 8 validation rows
    assert gate["by_batch_contexts"]["4"]["tokens_per_batch"] == 4 * (N_CTX - 1)
    price = read_price(run_dir, tiny_model(), tiny_tokens(88)[72:88], min_fires=1, rows_named="test rows")
    assert json.loads((run_dir / "read-price.json").read_text()) == price
    assert price["tokens"] == 16 * (N_CTX - 2) and price["latents"] == 64 and price["rows"] == "test rows"
    assert price["live"] > 1 and price["p90_over_p10"] >= 1


def test_scoring_a_finished_run_again_at_its_averaged_threshold_gives_what_a_run_that_kept_the_average_gives(tmp_path):
    import json

    from lsae.evaluation.reads import rescore_averaged
    from lsae.run import execute
    from test_training import GTHR_V2, make_cfg

    edits = {"trainable__calibration": None, "objective__terms": [], "log__every_steps": 1}
    first = execute(make_cfg(tmp_path, name="unit-first", trainable__activation=GTHR_V2, **edits), model=tiny_model())
    kept = execute(make_cfg(tmp_path, name="unit-kept", trainable__activation={**GTHR_V2, "average_from_step": 12}, **edits), model=tiny_model())
    out = rescore_averaged(tmp_path / "runs" / "unit-first", tiny_model(), share=0.25)       # the last 4 of 16 steps
    final = json.loads((tmp_path / "runs" / "unit-first" / "final.json").read_text())
    assert final["eval_averaged"] == out and final["eval"] == first["eval"]                  # the first scores are kept
    assert final["averaged"]["from_step"] == 12 and final["averaged"]["steps"] == 4
    for key in ("l0", "explained_variance", "ce_delta", "kl"):
        assert out[key] == pytest.approx(kept["eval"][key], rel=1e-5), key
    assert first["eval"]["l0"] == pytest.approx(kept["eval_last_value"]["l0"])


def test_a_run_that_did_not_log_every_step_cannot_be_scored_at_an_average_of_its_threshold(tmp_path):
    from lsae.evaluation.reads import rescore_averaged
    from lsae.run import execute
    from test_training import GTHR_V2, make_cfg

    execute(make_cfg(tmp_path, trainable__activation=GTHR_V2, trainable__calibration=None, objective__terms=[], log__every_steps=4),
            model=tiny_model())
    with pytest.raises(ValueError, match="every step"):
        rescore_averaged(tmp_path / "runs" / "unit-A", tiny_model(), share=0.25)


# --------------------------------------------------------------------------- dead latents (plan of 2026-11-16)


def test_firing_statistics_count_each_latents_fires_and_sum_its_activations_over_the_tokens_read():
    from lsae.evaluation.reads import firing_statistics

    model, tokens = tiny_model(), tiny_tokens(8)
    site = SiteSection(input="blocks.0.hook_resid_pre", target="blocks.0.hook_resid_pre")
    m = make(d_in=D_MODEL, d_out=D_MODEL, calibration=None)
    from lsae.data.activations import read_site
    x, _ = read_site(model, site, torch.from_numpy(tokens.astype(np.int64)))
    x = x[:, 1:].reshape(-1, D_MODEL)
    m.fit_scales([type(batch())(x_in=x, x_tgt=x)])
    stats = firing_statistics(model, m, tokens, site, batch_contexts=4, drop_first_position=True, device="cpu")
    _, acts = m.reconstruct(x)
    assert stats["tokens"] == 8 * (N_CTX - 1)
    assert torch.equal(stats["fires"], (acts != 0).sum(0).double())
    assert torch.allclose(stats["activation"], acts.sum(0).double(), rtol=1e-5)


def test_a_finished_run_is_read_for_its_dead_latents_its_validation_score_and_its_thresholds(tmp_path):
    import json

    from lsae.evaluation.reads import read_dead
    from lsae.run import execute
    from test_training import make_cfg

    cfg = make_cfg(tmp_path)
    execute(cfg, model=tiny_model())
    run_dir = tmp_path / "runs" / "unit-A"
    out = read_dead(run_dir, tiny_model(), tiny_tokens(88)[72:88], rows_named="test rows", silent_tokens=100)
    assert json.loads((run_dir / "read-dead.json").read_text()) == out
    final = json.loads((run_dir / "final.json").read_text())
    assert out["aux"] == {"dead_tokens": cfg.trainable.aux.dead_tokens, "coefficient": cfg.trainable.aux.coefficient}
    assert out["val"]["contexts"] == 8 and out["val"]["explained_variance"] < 1 and out["val"]["l0"] > 0
    assert out["eval_never_fired"] == final["eval"]["dead_frac"] and out["gate_scale"] == 1.0
    held = out["held_out"]
    assert held["rows"] == "test rows" and held["tokens"] == 16 * (N_CTX - 1) and 0 <= held["never_fired"] <= 1
    assert sum(row["latents"] for row in held["by_rate_decade"]) + round(held["never_fired"] * 64) == 64
    assert set(out["training"]) == {"silent_tokens", "silent", "own_window", "silent_own_window"} and out["training"]["silent_tokens"] == 100
    assert -1 <= out["thresholds"]["rank_correlation_with_firing_rate"] <= 1   # a JumpReLU run has a threshold per latent
    assert all("median_threshold" in row for row in out["thresholds"]["by_rate_decade"])


def test_a_batchtopk_run_has_no_per_latent_thresholds_to_read(tmp_path):
    from lsae.evaluation.reads import read_dead
    from lsae.run import execute
    from test_training import make_cfg

    cfg = make_cfg(tmp_path, trainable__activation={"kind": "batchtopk", "k": 4, "threshold_momentum": 0.9, "threshold_start_step": 0},
                   trainable__calibration=None, objective__terms=[])
    execute(cfg, model=tiny_model())
    out = read_dead(tmp_path / "runs" / "unit-A", tiny_model(), tiny_tokens(88)[72:88])
    assert "thresholds" not in out
