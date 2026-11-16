"""Stage 5 of the plan of 2026-11-14: one gate for training and inference on a cross-layer transcoder.

The setup is T4's (GPT-2 small, all twelve MLPs, 4,096 latents a layer, 102M tokens, total budgets of 120 and 240
active latents a token, T4's optimiser). Two arms, three seeds, runs named ``s5-<arm>-k<k per layer>-s<seed>``:

- ``CL-BatchTopK``: cross-layer BatchTopK as in arXiv 2611.09233, section 4.2: T4's cross-layer TopK with the
  selection made over the whole batch. The same budget schedule (ten times the budget, falling linearly over the
  first quarter) and the same auxiliary loss.
- ``CL-gthr-v2``: one threshold on the score BatchTopK ranks by, under the normalised dual step with the settings
  stage 2 froze, after a start of 10% of the steps that selects like cross-layer BatchTopK. Its target is the
  scheduled budget for as long as the schedule runs.

How BatchTopK is scored (``scripts/score_clt.py``), four ways:

- ``training``: its own selection, over each evaluation batch;
- ``published``: the paper's thresholds, "estimated by averaging, over training batches, the smallest activation of
  that latent that survived selection". The paper does not say over which batches; here the last tenth of training;
- ``quantile``: a threshold per latent at which it fires as often as the selection made it fire, set on 200
  validation contexts;
- ``global``: one threshold on the score at which the total count is the budget, set on the same contexts.

The threshold arm is scored as trained. Readouts: total and per-layer L0, FVU (mean over layers), the model's loss
increase with every MLP replaced, and the share of latents that never fire.

"Rule: claim 'one gate for training and inference' if gthr-v2 is within 1% of target L0 and within both margins of
BatchTopK's training-mode score, while every deployable BatchTopK gate misses L0 by more than 1% or loses more than
a margin." Fixed here before any run, where the plan leaves it open:

- the margins are the plan's, applied to FVU where a dictionary has explained variance: 0.005 of FVU, and 5% of
  BatchTopK's training-mode loss increase; a deficit is the mean over seeds of the paired difference;
- "within 1% of target L0" binds every seed; a deployable gate "misses" when its mean L0 over seeds is more than
  1% from the target, and "loses more than a margin" against BatchTopK's own training-mode score;
- the claim is made per budget, and reported for both.
"""

import statistics

from lsae.experiments import controller, t4
from lsae.experiments.reading import LOSS_MARGIN_SHARE, MARGIN

KS = t4.KS
SEEDS = t4.SEEDS
ARMS = ("CL-BatchTopK", "CL-gthr-v2")
DEPLOYABLE = ("published", "quantile", "global")
CALIBRATION_CONTEXTS = 200


def config(arm: str, k: int, seed: int) -> dict:
    c = t4.config("CL-TopK", k, seed)
    steps = c["optim"]["train_contexts"] // c["data"]["batch_contexts"]
    schedule = {key: c["trainable"]["activation"][key] for key in ("k", "warmup_from", "warmup_steps")}
    if arm == "CL-BatchTopK":
        c["trainable"]["activation"] = {"kind": "cross_layer_batchtopk", **schedule, "threshold_from_step": round(0.9 * steps)}
    elif arm == "CL-gthr-v2":
        c["trainable"]["activation"] = {"kind": "cross_layer_threshold", **schedule, "initial_threshold": 0.001,
                                        "normalised": {"gain": controller.GAIN},
                                        "hand_over": {"steps": round(controller.HAND_OVER_SHARE * steps)},
                                        "average_from_step": controller.average_from(steps)}
    else:
        raise ValueError(f"unknown arm {arm!r}")
    c["run"].update({"name": f"s5-{arm}-k{k}-s{seed}", "arm": arm, "test": "crosslayer"})
    c["eval"]["spliced_loss"] = True
    return c


def smoke_config() -> dict:
    """Cross-layer BatchTopK at full size for a hundred steps: enough to run the scoring of its gates on a real GPU
    before a four-hour run depends on it. Its numbers are not results."""
    c = config("CL-BatchTopK", KS[0], SEEDS[0])
    c["run"].update({"name": f"s5smoke-CL-BatchTopK-k{KS[0]}-s{SEEDS[0]}", "test": "crosslayer-smoke"})
    c["optim"].update({"train_contexts": 100 * c["data"]["batch_contexts"], "warmup_steps": 10})
    c["trainable"]["activation"].update({"warmup_steps": 25, "threshold_from_step": 50})
    c["eval"]["contexts"] = 8
    return c


def configs() -> list[dict]:
    return [config(arm, k, seed) for arm in ARMS for k in KS for seed in SEEDS]


def rule(cell: dict[str, list[dict]], target: float) -> dict:
    """The stage's verdict at one budget. ``cell`` maps "training", "published", "quantile", "global" (BatchTopK, gated
    that way) and "gthr-v2" to one evaluation per seed, in the same seed order."""
    reference = cell["training"]
    loss_margin = LOSS_MARGIN_SHARE * statistics.fmean(e["ce_delta"] for e in reference)

    def deficit(scored: list[dict]) -> tuple[float, float]:
        return (statistics.fmean(e["fvu"] - r["fvu"] for e, r in zip(scored, reference)),
                statistics.fmean(e["ce_delta"] - r["ce_delta"] for e, r in zip(scored, reference)))

    def within(scored: list[dict]) -> bool:
        d_fvu, d_loss = deficit(scored)
        return d_fvu <= MARGIN and d_loss <= loss_margin

    ours = cell["gthr-v2"]
    ours_on_target = all(abs(e["l0"] - target) <= controller.L0_TOLERANCE * target for e in ours)
    deployable = {}
    for gate in DEPLOYABLE:
        miss = abs(statistics.fmean(e["l0"] for e in cell[gate]) / target - 1)
        d_fvu, d_loss = deficit(cell[gate])
        if miss > controller.L0_TOLERANCE:
            deployable[gate] = f"misses L0 by {miss:.1%}"
        elif not within(cell[gate]):
            deployable[gate] = f"loses more than a margin (FVU {d_fvu:+.3f}; loss increase {d_loss / (loss_margin / LOSS_MARGIN_SHARE):+.1%})"
        else:
            deployable[gate] = "holds: on target and within both margins"
    return {"ours_on_target": ours_on_target, "ours_within": within(ours), "ours_deficit": deficit(ours), "deployable": deployable,
            "claim": ours_on_target and within(ours) and not any(text.startswith("holds") for text in deployable.values())}
