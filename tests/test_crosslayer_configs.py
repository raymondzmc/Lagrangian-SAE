"""Stage 5a of the plan of 2026-11-14: the two cross-layer arms' configs and the rule they are read by."""

import pytest

from lsae.config import RunConfig
from lsae.experiments import crosslayer, t4

from test_screen import differing


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


RUNS = by_name(crosslayer.configs())


def test_stage_5a_is_two_arms_at_total_budgets_of_120_and_240_on_three_seeds():
    assert sorted(RUNS) == sorted(f"s5-{arm}-k{k}-s{seed}" for arm in ("CL-BatchTopK", "CL-gthr-v2") for k in (10, 20) for seed in (42, 0, 1))
    for c in RUNS.values():
        cfg = RunConfig.model_validate(c)
        assert cfg.run.test == "crosslayer" and cfg.n_steps == 25000 and cfg.eval.spliced_loss is True


def test_cross_layer_batchtopk_is_t4s_cross_layer_topk_with_the_selection_over_the_batch():
    ours, theirs = RUNS["s5-CL-BatchTopK-k10-s0"], t4.config("CL-TopK", 10, 0)
    assert differing(ours, theirs) == {"run.name", "run.arm", "run.test", "trainable.activation.kind",
                                       "trainable.activation.threshold_from_step", "eval.spliced_loss"}
    activation = ours["trainable"]["activation"]
    assert (activation["k"], activation["warmup_from"], activation["warmup_steps"]) == (120, 1200, 6250)   # T4's budget schedule
    assert activation["threshold_from_step"] == 22500   # the published thresholds average the last tenth of training


def test_the_threshold_arm_shares_that_budget_schedule_and_hands_over_after_a_tenth_of_training():
    ours, theirs = RUNS["s5-CL-gthr-v2-k20-s1"], RUNS["s5-CL-BatchTopK-k20-s1"]
    assert {path.split(".activation")[0] for path in differing(ours, theirs)} == {"run.name", "run.arm", "trainable"}
    assert ours["trainable"]["activation"] == {"kind": "cross_layer_threshold", "k": 240, "warmup_from": 2400, "warmup_steps": 6250,
                                               "initial_threshold": 0.001, "normalised": {"gain": 0.2}, "hand_over": {"steps": 2500},
                                               "average_from_step": 25000 - 1250}


def scores(training, published, quantile, one_threshold, ours):
    """One cell: (L0, FVU, loss increase) for each way BatchTopK is gated and for the threshold arm, three seeds alike."""
    def rows(l0, fvu, loss):
        return [{"l0": l0, "fvu": fvu, "ce_delta": loss} for _ in range(3)]
    return {"training": rows(*training), "published": rows(*published), "quantile": rows(*quantile),
            "global": rows(*one_threshold), "gthr-v2": rows(*ours)}


def test_the_claim_needs_the_threshold_arm_on_target_and_level_and_every_deployable_gate_off():
    cell = scores((120, 0.30, 1.0), published=(96, 0.33, 1.2), quantile=(120.5, 0.32, 1.1), one_threshold=(117, 0.30, 1.0),
                  ours=(120.6, 0.302, 1.02))
    verdict = crosslayer.rule(cell, 120)
    assert verdict["ours_on_target"] and verdict["ours_within"]
    assert verdict["deployable"] == {"published": "misses L0 by 20.0%", "quantile": "loses more than a margin (FVU +0.020; loss increase +10.0%)",
                                     "global": "misses L0 by 2.5%"}
    assert verdict["claim"] is True


def test_a_deployable_batchtopk_gate_that_holds_up_denies_the_claim_and_is_named():
    cell = scores((120, 0.30, 1.0), published=(96, 0.33, 1.2), quantile=(120.5, 0.32, 1.1), one_threshold=(120.4, 0.301, 1.01),
                  ours=(120.6, 0.302, 1.02))
    verdict = crosslayer.rule(cell, 120)
    assert verdict["claim"] is False and verdict["deployable"]["global"] == "holds: on target and within both margins"


def test_a_threshold_arm_off_target_or_behind_denies_the_claim():
    off = scores((120, 0.30, 1.0), (96, 0.33, 1.2), (90, 0.32, 1.1), (117, 0.30, 1.0), ours=(123, 0.30, 1.0))
    behind = scores((120, 0.30, 1.0), (96, 0.33, 1.2), (90, 0.32, 1.1), (117, 0.30, 1.0), ours=(120, 0.31, 1.0))
    assert crosslayer.rule(off, 120)["claim"] is False and not crosslayer.rule(off, 120)["ours_on_target"]
    assert crosslayer.rule(behind, 120)["claim"] is False and not crosslayer.rule(behind, 120)["ours_within"]
