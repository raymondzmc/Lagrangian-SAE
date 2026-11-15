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
                                               "normalised": {"gain": 0.2}, "hand_over": {"steps": 3750},
                                               "average_from_step": 37500 - 1875}


def test_the_warm_start_is_t1s_method_without_calibration_with_the_wider_kernel_and_a_tenth_of_training_as_batchtopk():
    ours = RUNS["s4-warm-10+bw-0.03-k64-s1"]
    apart = differing(ours, t1.config("A-nocal", 64, 1))
    assert apart == {"run.name", "run.arm", "run.test", "trainable.activation.bandwidth", "trainable.activation.warm_start", "eval.matched"}
    assert ours["trainable"]["activation"]["bandwidth"] == 0.03
    assert ours["trainable"]["activation"]["warm_start"] == {"k": 64, "steps": 3750, "threshold_momentum": 0.999}


# ----------------------------------------------------------------------------- stage 4b: higher budgets


def test_stage_4b_is_the_three_arms_at_128_and_256_on_two_seeds_and_a_tanh_penalty_sweep():
    high = by_name(scale.high_configs())
    assert len(high) == 3 * 2 * 2 + 4 * 2
    assert "s4-gthr-v2-k256-s0" in high and "s4-BatchTopK-k128-s42" in high and "s4-warm-10+bw-0.03-k128-s1" not in high
    for c in high.values():
        RunConfig.model_validate(c)


def test_the_tanh_penalty_arm_is_the_published_recipe_on_t1s_data_and_optimiser():
    high = by_name(scale.high_configs())
    c = high["s4-J-tanh-x0.1-k0-s42"]
    reference = t1.config("A-nocal", 16, 42)
    assert c["optim"] == reference["optim"] and c["data"] == reference["data"] and c["site"] == reference["site"]
    trainable = c["trainable"]
    assert trainable["activation"] == {"kind": "jumprelu", "bandwidth": 2.0, "initial_threshold": 0.1, "tanh_scale": 4.0,
                                       "preact_coefficient": 3e-6}
    assert trainable["normalise"]["kind"] == "mean_norm_sqrt_d" and trainable["recon"] == {"space": "normalised", "reduction": "sum"}
    assert trainable["aux"] is None and trainable["calibration"] is None
    term, = c["objective"]["terms"]
    assert term["penalty"] == {"kind": "linear"} and term["controller"] == {"kind": "ramp", "value": 0.1, "warmup_steps": 37500}
    assert "matched" not in c["eval"]   # read by interpolation between coefficients, not by re-solving a gate
    assert sorted(float(name.split("-x")[1].split("-")[0]) for name in high if "J-tanh" in name and name.endswith("s0")) == [0.04, 0.1, 0.25, 0.6]
