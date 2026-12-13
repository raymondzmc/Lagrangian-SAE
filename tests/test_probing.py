"""Sparse probing (plans/archive/2026-11-25-qwen3.md, section 4), on the tiny model and synthetic data."""
import numpy as np
import pytest
import torch

from lsae.data.fused import forward
from lsae.experiments import probing as P

from helpers import tiny_model, unsettled
from test_mask import make, tokens
from test_usefulness import corrected


def test_the_split_is_balanced_in_training_and_leaves_every_other_row_for_the_test():
    y = np.array([0] * 3000 + [1] * 2000)
    train, test = P.split(y)
    assert len(train) == 1024 and y[train].sum() == 512 and len(set(train) & set(test)) == 0 and len(train) + len(test) == 5000
    again, _ = P.split(y)
    assert (train == again).all()
    small = np.array([0] * 400 + [1] * 328)          # the smallest dataset: 728 rows
    train, test = P.split(small)
    assert len(train) == 606 and small[train].sum() == 303 and small[test].sum() == 25   # 25 of the rarer class kept for the test
    rare = np.array([0] * 4000 + [1] * 200)
    train, test = P.split(rare)
    assert rare[train].sum() == 175 and len(train) == 350 and rare[test].sum() == 25


def test_the_units_are_ranked_by_the_absolute_gap_in_class_means():
    x = torch.zeros(8, 5)
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    x[4:, 3] = 2.0       # the largest gap
    x[:4, 1] = 1.0       # a negative gap, second
    x[::2, 0] = 5.0      # large activations, no gap
    assert P.ranked_units(x, y, 2).tolist() == [3, 1]


def test_a_probe_finds_a_separable_unit_and_not_noise():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 600)
    signal = (y + rng.normal(0, 0.3, 600)).reshape(-1, 1).astype(np.float32)
    noise = rng.normal(0, 1, (600, 1)).astype(np.float32)
    for penalty in ("l1", "l2"):
        assert P.fit_probe(signal[:400], y[:400], signal[400:], y[400:], penalty)["test_auc"] > 0.95
        assert 0.35 < P.fit_probe(noise[:400], y[:400], noise[400:], y[400:], penalty)["test_auc"] < 0.65


def test_probing_a_dataset_gives_one_row_a_k_with_the_units_it_used():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 500)
    units = torch.tensor(rng.normal(0, 1, (500, 40)), dtype=torch.float16)
    units[:, 7] += torch.tensor(3.0 * y, dtype=torch.float16)
    rows = P.probe_dataset(units, y, ks=(1, 4, 64), penalty="l2")
    assert [r["k"] for r in rows] == [1, 4] and rows[0]["units"] == [7] and rows[0]["test_auc"] > 0.9
    assert rows[0]["train"] + rows[0]["test"] == 500
    by = {"a": rows, "b": rows}
    assert P.summary(by) == {1: pytest.approx(rows[0]["test_auc"]), 4: pytest.approx(rows[1]["test_auc"])}


def test_the_paired_comparison_reads_ahead_behind_and_level():
    def rows(aucs):
        return {f"d{i}": [{"k": 16, "test_auc": a}] for i, a in enumerate(aucs)}
    base = rows([0.7, 0.8, 0.75, 0.9])
    assert P.paired(rows([0.75, 0.86, 0.80, 0.94]), base, 16)["standing"] == "ahead"
    assert P.paired(base, rows([0.75, 0.86, 0.80, 0.94]), 16)["standing"] == "behind"
    level = P.paired(rows([0.75, 0.75, 0.80, 0.85]), base, 16)
    assert level["standing"] == "level" and level["datasets"] == 4 and level["mean"] == pytest.approx(0.0)


def test_last_token_units_are_each_prompts_own_last_position_whatever_it_is_batched_with():
    model = unsettled(tiny_model())
    ids = [tokens(seed=s)[0, :n].tolist() for s, n in ((0, 5), (1, 9), (2, 12), (3, 7), (4, 12))]
    together = P.last_token_units(model, None, ids, batch_tokens=10 ** 6, device="cpu")
    alone = P.last_token_units(model, None, ids, batch_tokens=1, device="cpu")
    assert together.shape == (5, 2 * 32) and torch.allclose(together.float(), alone.float(), atol=2e-3)
    captured = forward(model, torch.tensor([ids[1]]), capture={(0, "mlp_post"), (1, "mlp_post")}).captured
    direct = torch.cat([captured[0, "mlp_post"][0, -1], captured[1, "mlp_post"][0, -1]])
    assert torch.allclose(together[1].float(), direct, atol=2e-3)


def test_a_masked_models_units_are_the_values_it_uses_kept_or_off():
    model = unsettled(tiny_model())
    m = make(model, first=1, kind="topk_layer", k=[8, 8])
    m.prepare([tokens(seed=0), tokens(seed=1)])
    ids = [tokens(seed=s)[0, :n].tolist() for s, n in ((0, 6), (1, 11))]
    units = P.last_token_units(model, m, ids, batch_tokens=10 ** 6, device="cpu").float()
    for row, prompt in zip(units, ids):
        kept = m.kept(torch.tensor([prompt]))[0, -1]                       # [layers, neurons]
        off = m.baseline.flatten()
        assert int(kept.sum()) == 16
        assert torch.allclose(row[~kept.flatten()], off[~kept.flatten()], atol=2e-3)       # dropped: the off value
        assert not torch.allclose(row[kept.flatten()], off[kept.flatten()], atol=2e-3)     # kept: its own activation
    with_correction = P.last_token_units(model, corrected(model), ids, batch_tokens=10 ** 6, device="cpu")
    assert with_correction.shape == units.shape and not torch.allclose(with_correction[:, 32:].float(), units[:, 32:], atol=1e-4)


def test_the_random_control_probes_as_many_units_drawn_once_and_scores_near_chance_on_noise():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 200)
    units = torch.tensor(rng.normal(size=(400, 64)), dtype=torch.float32)
    units[:, 7] += torch.tensor(3.0 * y, dtype=torch.float32)                    # one unit carries the label
    p = P.prepare(units, y, ks=(1, 4), random_seed=5)
    again = P.prepare(units, y, ks=(1, 4), random_seed=5)
    assert p["random_order"] == again["random_order"] and len(p["random_order"]) == 4 and 7 not in p["random_order"][:1]
    rows = P.fit_prepared(p, ks=(1, 4))
    assert rows[0]["units"] == [7] and rows[0]["test_auc"] > 0.9
    assert all("random_test_auc" in r for r in rows) and rows[0]["random_test_auc"] < 0.7
    assert set(P.random_summary({"d": rows})) == {1, 4}
    assert "random_test_auc" not in P.fit_prepared(P.prepare(units, y, ks=(1,)), ks=(1,))[0]
