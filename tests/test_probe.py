"""The improvement loop's probe: its schedule, what it writes, and that it only reads."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from lsae.config import RunConfig
from lsae.evaluation.mask import evaluate_mask
from lsae.run import execute, load_run
from lsae.training import probe as P

from helpers import tiny_model, unsettled
from test_mask_run import mask_cfg


def probed(tmp_path, name, probe=True, **changes) -> RunConfig:
    d = mask_cfg(tmp_path, name=name, **{k: v for k, v in changes.items() if k in ("mask", "terms", "train_contexts")}).to_dict()
    d["trainable"].update({k: v for k, v in changes.items() if k in ("correction", "train", "correction_lr")})
    d["eval"]["matched"] = {"target_l0": 8.0, "split": "val", "contexts": 8, "tolerance": 0.01}
    if probe:
        d["log"]["probe"] = {"rows": [2000, 2008], "deep_points": 5, "final_rows": [2000, 2008]}
    return RunConfig.model_validate(d)


def table(tmp_path, name) -> pd.DataFrame:
    return pd.read_parquet(tmp_path / "runs" / name / "metrics.parquet")


def value(t, metric, step, layer=-1) -> float:
    rows = t[(t.metric == metric) & (t.step == step) & (t.layer == layer)]
    assert len(rows) == 1, (metric, step, layer, len(rows))
    return float(rows.value.iloc[0])


def test_the_schedule_is_every_10_steps_to_500_then_every_50_and_deep_points_are_log_spaced_light_points():
    light = P.light_steps(5000)
    assert light[:3] == [0, 10, 20] and 500 in light and 550 in light and 510 not in light and light[-1] == 5000
    assert len(light) == 51 + 90
    deep = P.deep_steps(5000, 14)
    assert deep[0] == 0 and deep[-1] == 5000 and 10 in deep and set(deep) <= set(light) and 12 <= len(deep) <= 14
    ratios = [b / a for a, b in zip(deep[2:], deep[3:])]
    assert max(ratios) < 2.6                      # no gap much wider than the others on a log axis
    assert P.light_steps(0) == [0] and P.deep_steps(0, 14) == [0]
    assert P.snapshot_fractions(5000) == [0.01, 0.031623, 0.1, 0.316228, 1.0]


def test_frequent_ids_are_the_most_common_ids_that_make_up_half_the_text():
    rows = np.array([[0] * 6 + [1] * 3 + [2, 3, 4]])
    assert P.frequent_ids(rows, 6).tolist() == [True, False, False, False, False, False]
    assert P.frequent_ids(np.array([[0, 0, 1, 1, 2, 3]]), 5).tolist() == [True, True, False, False, False]


def test_a_joint_run_writes_every_quantity_under_schema_names_and_the_probe_does_not_change_the_run(tmp_path):
    joint = {"correction": "recon_skip", "train": "both", "correction_lr": 1e-3}
    model = unsettled(tiny_model())
    final = execute(probed(tmp_path, "with", **joint), model=model)
    plain = execute(probed(tmp_path, "without", probe=False, **joint), model=model)
    a = torch.load(tmp_path / "runs" / "with" / "checkpoint.pt", weights_only=True)["trainable"]
    b = torch.load(tmp_path / "runs" / "without" / "checkpoint.pt", weights_only=True)["trainable"]
    assert all(torch.equal(a[key], b[key]) for key in a) and final["eval"]["kl"] == plain["eval"]["kl"]

    t = table(tmp_path, "with")
    assert set(t.metric) <= set(P.SCHEMA) and sorted(t.step.unique()) == P.light_steps(200)
    deep = P.deep_steps(200, 5)
    assert sorted(t[t.metric == "single_layer_kl"].step.unique()) == deep
    expected = set(P.SCHEMA) - {"kept_overlap_with_reference_mask", "correction_scale_change_from_start",   # (12 positions here)
                                "validation_kl_position_16_63", "validation_kl_position_64_127", "validation_kl_position_128_255"}
    assert set(t.metric) == expected

    # as prepared: nothing has moved, the correction is the identity, the bypass writes nothing
    for metric in ("selection_movement_from_start", "correction_recon_change_from_start", "correction_skip_norm",
                   "output_share_from_bypass"):
        assert value(t, metric, 0) == 0.0
    assert value(t, "active_count", 0) == pytest.approx(16.0, rel=0.2)
    for step in (0, 200):
        for layer in (-1, 0, 1):
            shares = [value(t, f"output_share_from_{part}", step, layer) for part in ("kept_neurons", "bypass", "offset")]
            assert sum(shares) == pytest.approx(1.0) and all(0 <= s <= 1 for s in shares)
        assert value(t, "active_count", step) == pytest.approx(sum(value(t, "active_count", step, layer) for layer in (0, 1)))
    assert value(t, "selection_movement_from_start", 200) > 0 and value(t, "correction_skip_norm", 200) > 0
    assert value(t, "output_share_from_bypass", 200) > 0
    assert 0 <= value(t, "kept_change_from_previous_log", 200) <= 1
    assert value(t, "kept_overlap_with_previous_log", 10) < 1.0     # thresholds at rate 0.02 change the kept set
    assert value(t, "train_kl_window_mean", 200) <= value(t, "train_kl_window_max", 200)
    assert value(t, "multiplier", 200) >= 0 and value(t, "learning_rate", 10) == pytest.approx(0.02)

    # the probe's own pass is the mask's: the same KL and count as the evaluation on the same rows
    cfg, store, _, mask = load_run(tmp_path / "runs" / "with", model)
    scored = evaluate_mask(model, mask, store.rows((2000, 2008)), 8, True, "cpu")
    assert value(t, "validation_kl", 200) == pytest.approx(scored["kl"], rel=1e-5)
    assert value(t, "active_count", 200) == pytest.approx(scored["active"], rel=1e-5)
    assert value(t, "active_count", 200, 1) == pytest.approx(scored["active_per_layer"][1], rel=1e-5)
    assert value(t, "active_count_spread_over_tokens", 200) == pytest.approx(scored["active_sd_over_tokens"], rel=0.02)
    # at exactly K the count is K and the validation number in final.json is scored at that scale
    assert final["validation_at_k"]["active"] == pytest.approx(8.0, rel=0.02)
    assert final["validation_at_k"]["gate_scale"] == final["eval_matched"]["gate_scale"]
    assert final["probe"]["probe_rows"] == len(t)


def test_uniform_top_k_overlaps_itself_exactly_and_has_no_selection_rows(tmp_path):
    model = unsettled(tiny_model())
    cfg = probed(tmp_path, "topk", mask={"kind": "topk_layer", "k": [4, 4]}, terms=[], correction="recon_skip", train="correction")
    execute(cfg, model=model)
    t = table(tmp_path, "topk")
    for step in (0, 200):
        assert value(t, "kept_overlap_with_topk", step) == 1.0 and value(t, "kept_share_inside_own_count_topk", step) == 1.0
        assert value(t, "active_count", step) == 8.0 and value(t, "active_count_spread_over_tokens", step) == 0.0
        assert value(t, "validation_kl_at_exactly_k", step) == pytest.approx(value(t, "validation_kl", step), rel=1e-6)
    assert not [m for m in t.metric.unique() if m.startswith("selection_")]
    assert value(t, "correction_gradient_half_batch_cosine", 200) <= 1.0
    assert value(t, "single_layer_fvu", 0, 0) > 0 and value(t, "single_layer_kl", 0, 1) > 0
    assert value(t, "validation_kl", 200) < value(t, "validation_kl", 0)        # the correction was trained


def test_single_layer_reads_replace_one_layer_only_and_the_reference_overlap_is_one_for_the_run_itself(tmp_path):
    model = unsettled(tiny_model())
    execute(probed(tmp_path, "first", mask={"kind": "topk_layer", "k": [4, 4]}, terms=[], train_contexts=0), model=model)
    t = table(tmp_path, "first")
    assert sorted(t.step.unique()) == [0]
    # with nothing replaced after it, the last layer's single-layer KL is the KL of a mask on that layer alone
    alone = execute(probed(tmp_path, "alone", probe=False, mask={"kind": "topk_layer", "k": [32, 4]}, terms=[], train_contexts=0), model=model)
    cfg, store, _, mask = load_run(tmp_path / "runs" / "alone", model)
    scored = evaluate_mask(model, mask, store.rows((2000, 2008)), 8, True, "cpu")
    assert value(t, "single_layer_kl", 0, 1) == pytest.approx(scored["kl"], rel=1e-5)   # 32 of 32 kept in layer 0: untouched
    d = probed(tmp_path, "second", mask={"kind": "topk_layer", "k": [4, 4]}, terms=[], train_contexts=0).to_dict()
    d["log"]["probe"]["reference"] = str(tmp_path / "runs" / "first")
    execute(RunConfig.model_validate(d), model=model)
    assert value(table(tmp_path, "second"), "kept_overlap_with_reference_mask", 0) == 1.0


def test_a_learned_split_trains_through_the_loop_with_the_multiplier_and_is_scored_at_exactly_k(tmp_path):
    model = unsettled(tiny_model())
    cfg = probed(tmp_path, "split", mask={"kind": "topk_scaled", "k": [4, 4], "learn_split": True}, correction="recon_skip",
                 train="both", correction_lr=1e-3)
    final = execute(cfg, model=model)
    t = table(tmp_path, "split")
    assert final["eval"]["active"] == 8.0 and final["validation_at_k"]["active"] == 8.0 and final["eval_matched"]["gate_scale"] == 1.0
    assert final["eval"]["active_sd_over_tokens"] == 0.0                         # the same count at every token
    assert value(t, "active_count", 200) == 8.0 and value(t, "active_count_spread_over_tokens", 200) == 0.0
    assert value(t, "kept_share_inside_own_count_topk", 0) == 1.0 and value(t, "selection_movement_from_start", 200) > 0
    assert sum(final["eval"]["active_per_layer"]) == 8.0
    rows = [json.loads(line) for line in (tmp_path / "runs" / "split" / "metrics.jsonl").read_text().splitlines()]
    assert abs(sum(r["active"] for r in rows[-40:]) / 40 - 8.0) <= 1.0           # the multiplier holds the training count near K
    assert final["trained_parameters"] == 64 + 2 + 2 * (2 * 16 * 16) + 2 * 16
