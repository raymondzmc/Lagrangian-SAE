"""Stage 4a of the plan of 2026-11-14: the two candidates and BatchTopK at T1's scale."""

from lsae.config import RunConfig
from lsae.experiments import scale, t1

from test_screen import differing


def by_name(configs):
    return {c["run"]["name"]: c for c in configs}


RUNS = by_name(scale.configs())


def test_stage_4a_is_three_arms_at_both_budgets_on_three_seeds_with_t1s_settings():
    assert len(RUNS) == 3 * 2 * 3
    for name, c in RUNS.items():
        cfg = RunConfig.model_validate(c)
        assert cfg.run.test == "scale" and cfg.n_steps == 37500 and cfg.trainable.n_latents == 24576
        assert c["optim"] == t1.config("BatchTopK", 16, cfg.run.seed)["optim"]   # the existing optimiser settings, every arm
        assert c["eval"]["matched"] == {"target_l0": float(scale.budget(c)), "split": "val", "contexts": 400, "tolerance": 0.001}


def test_batchtopk_is_t1s_batchtopk_scored_a_second_time():
    assert differing(RUNS["s4-BatchTopK-k64-s0"], t1.config("BatchTopK", 64, 0)) == {"run.name", "run.test", "eval.matched"}


def test_the_new_controller_is_batchtopk_with_its_gate_replaced_and_the_settings_stage_2_froze():
    ours, theirs = RUNS["s4-gthr-v2-k16-s42"], RUNS["s4-BatchTopK-k16-s42"]
    assert {path.split(".activation")[0] for path in differing(ours, theirs)} == {"run.name", "run.arm", "trainable"}
    assert ours["trainable"]["activation"] == {"kind": "global_threshold", "k": 16, "initial_threshold": 0.001,
                                               "normalised": {"gain": 0.2}, "hand_over": {"steps": 3750}}


def test_the_warm_start_is_t1s_method_without_calibration_with_the_wider_kernel_and_a_tenth_of_training_as_batchtopk():
    ours = RUNS["s4-warm-10+bw-0.03-k64-s1"]
    apart = differing(ours, t1.config("A-nocal", 64, 1))
    assert apart == {"run.name", "run.arm", "run.test", "trainable.activation.bandwidth", "trainable.activation.warm_start", "eval.matched"}
    assert ours["trainable"]["activation"]["bandwidth"] == 0.03
    assert ours["trainable"]["activation"]["warm_start"] == {"k": 64, "steps": 3750, "threshold_momentum": 0.999}
