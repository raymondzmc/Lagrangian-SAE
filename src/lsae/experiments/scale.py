"""Stage 4 of the plan of 2026-11-14: the candidates at T1's scale (GPT-2 small, the residual stream entering
block 8, 24,576 latents, 307M tokens, T1's optimiser settings for every arm).

4a: BatchTopK, ``gthr-v2`` and ``warm-10+bw-0.03`` at k = 16 and 64 on three seeds. Runs are named
``s4-<arm>-k<k>-s<seed>``.

- ``BatchTopK`` is T1's arm, run again because T1 kept no checkpoint of it and the comparison is at a matched count.
- ``gthr-v2`` is that config with the gate replaced: the settings stage 2 froze (gain 0.2, hand-over after the first
  10% of steps, both memories 0.99 a step).
- ``warm-10+bw-0.03`` is T1's ``A-nocal`` with the kernel at 0.03 and BatchTopK's selection for the first 10% of
  steps; the running threshold's memory is T1's for BatchTopK (0.999), as the screen's 0.99 was that value at the
  screen's length.

Every run is scored a second time with its count matched on 400 validation contexts.

"Rule for 4a: report a tie if both candidates are within both margins at both budgets, and a lead only beyond the
margin in every seed." Read by ``controller.against`` (count-matched scores, paired by seed).
"""

from lsae.experiments import controller, t1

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
                                            "hand_over": {"steps": round(controller.HAND_OVER_SHARE * steps)}}
        elif arm != "BatchTopK":
            raise ValueError(f"unknown arm {arm!r}")
    c["run"].update({"name": f"s4-{arm}-k{k}-s{seed}", "arm": arm, "test": "scale"})
    c["eval"]["matched"] = {"target_l0": float(k), "split": "val", "contexts": MATCH_CONTEXTS, "tolerance": 0.001}
    return c


def configs(ks=KS, seeds=SEEDS) -> list[dict]:
    return [config(arm, k, seed) for arm in ARMS for k in ks for seed in seeds]
