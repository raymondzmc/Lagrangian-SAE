"""Stage 4 of the plan of 2026-11-14: the candidates at T1's scale (GPT-2 small, the residual stream entering
block 8, 24,576 latents, 307M tokens, T1's optimiser settings for every arm).

4a: BatchTopK, ``gthr-v2`` and ``warm-10+bw-0.03`` at k = 16 and 64 on three seeds. Runs are named
``s4-<arm>-k<k>-s<seed>``.

- ``BatchTopK`` is T1's arm, run again because T1 kept no checkpoint of it and the comparison is at a matched count.
- ``gthr-v2`` is that config with the gate replaced: the settings stage 2 froze (gain 0.2, hand-over after the first
  10% of steps, both memories 0.99 a step), shipping the mean of its threshold over the last 5% of steps.
- ``warm-10+bw-0.03`` is T1's ``A-nocal`` with the kernel at 0.03 and BatchTopK's selection for the first 10% of
  steps; the running threshold's memory is T1's for BatchTopK (0.999), as the screen's 0.99 was that value at the
  screen's length.

Every run is scored a second time with its count matched on 400 validation contexts.

"Rule for 4a: report a tie if both candidates are within both margins at both budgets, and a lead only beyond the
margin in every seed." Read by ``controller.against`` (count-matched scores, paired by seed).

4b: the same three at k = 128 and 256 on two seeds, and a JumpReLU dictionary under the tanh penalty of Conerly et
al. ("Dictionary learning optimization techniques", Circuits Updates, January 2025) at four coefficients on two seeds,
read at L0 = 128 and 256 by interpolation between coefficients. The recipe as far as this pipeline has it: inputs
scaled to a mean norm of sqrt(d), squared error summed over dimensions, tanh(4 a) summed over latents under a
coefficient that rises linearly over the whole run, thresholds started at 0.1 with a kernel of width 2, and the
pre-activation loss at 3e-6. Not as published: the decoder's rows are kept at unit norm (so the penalty's decoder-norm
factor is 1), the encoder bias starts at zero, and the optimiser and its schedule are T1's, as the plan asks for every
arm. The four coefficients are a guess, made before any run, from the threshold-as-price reading (a kept activation
must be worth about the square root of the coefficient): 0.04, 0.1, 0.25 and 0.6. If they do not bracket both
budgets the report says so.
"""

from lsae.experiments import controller, t1

HIGH_KS = (128, 256)
HIGH_SEEDS = (42, 0)
TANH_COEFFICIENTS = (0.04, 0.1, 0.25, 0.6)

KS = (16, 64)
SEEDS = (42, 0, 1)
ARMS = ("BatchTopK", "gthr-v2", "warm-10+bw-0.03")
MATCH_CONTEXTS = 400


def budget(c: dict) -> int:
    activation = c["trainable"]["activation"]
    return int(activation["k"]) if "k" in activation else int(c["objective"]["terms"][0]["target"])


def config(arm: str, k: int, seed: int) -> dict:
    if arm == "warm-10+bw-0.03":
        c = t1.config("A-nocal", k, seed)
        steps = c["optim"]["train_contexts"] // c["data"]["batch_contexts"]
        c["trainable"]["activation"]["bandwidth"] = 0.03
        c["trainable"]["activation"]["warm_start"] = {"k": k, "steps": round(controller.HAND_OVER_SHARE * steps),
                                                      "threshold_momentum": 0.999}
    else:
        c = t1.config("BatchTopK", k, seed)
        steps = c["optim"]["train_contexts"] // c["data"]["batch_contexts"]
        if arm == "gthr-v2":
            c["trainable"]["activation"] = {"kind": "global_threshold", "k": k, "initial_threshold": 0.001,
                                            "normalised": {"gain": controller.GAIN},
                                            "hand_over": {"steps": round(controller.HAND_OVER_SHARE * steps)},
                                            "average_from_step": controller.average_from(steps)}
        elif arm != "BatchTopK":
            raise ValueError(f"unknown arm {arm!r}")
    c["run"].update({"name": f"s4-{arm}-k{k}-s{seed}", "arm": arm, "test": "scale"})
    c["eval"]["matched"] = {"target_l0": float(k), "split": "val", "contexts": MATCH_CONTEXTS, "tolerance": 0.001}
    return c


def configs(ks=KS, seeds=SEEDS) -> list[dict]:
    return [config(arm, k, seed) for arm in ARMS for k in ks for seed in seeds]


def tanh_config(coefficient: float, seed: int) -> dict:
    c = t1.config("A-nocal", 16, seed)
    steps = c["optim"]["train_contexts"] // c["data"]["batch_contexts"]
    c["trainable"].update({
        "activation": {"kind": "jumprelu", "bandwidth": 2.0, "initial_threshold": 0.1, "tanh_scale": 4.0, "preact_coefficient": 3e-6},
        "normalise": {"kind": "mean_norm_sqrt_d", "batches": c["trainable"]["normalise"]["batches"]},
        "recon": {"space": "normalised", "reduction": "sum"},
        "aux": None,
    })
    c["objective"]["terms"] = [{"count": "l0", "target": 1.0, "sense": "upper", "penalty": {"kind": "linear"},
                                "controller": {"kind": "ramp", "value": coefficient, "warmup_steps": steps}}]
    c["run"].update({"name": f"s4-J-tanh-x{coefficient:g}-k0-s{seed}", "arm": f"J-tanh-x{coefficient:g}", "test": "scale"})
    return c


def high_configs() -> list[dict]:
    return configs(HIGH_KS, HIGH_SEEDS) + [tanh_config(coefficient, seed) for coefficient in TANH_COEFFICIENTS for seed in HIGH_SEEDS]
