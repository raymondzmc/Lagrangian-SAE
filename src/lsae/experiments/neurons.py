"""The plan of 2026-11-17 (plans/2026-11-17-icml-neuron-basis.md): learned thresholds on the model's own neurons
against stronger baselines, at higher shares and on a larger model.

Settings and the learned arm are T3's (``lsae.experiments.t3``). ``QWEN15`` is Qwen2.5-1.5B, which reads the token
file of Qwen2.5-0.5B (the two tokenizers are checked to agree before any run, ``scripts/check_tokenizers.py``).

``timing_configs`` is gate 0's pilot: a tenth of one threshold run on the larger model at 5% of its neurons, at
8 contexts a step and again at 4 in case 8 do not fit a 24 GB card.
"""

import dataclasses

from lsae.experiments import t3

STEP_SIZE, PROPORTIONAL_GAIN, LR = 0.1, 1.0, 0.1  # what T3's pilots chose, on both of its models

QWEN15 = dataclasses.replace(t3.QWEN, test="nq15", model="Qwen/Qwen2.5-1.5B", n_layers=28, n_neurons=8960,
                             budgets=(12544, 75264),  # 448 and 2,688 neurons a layer: 5% and 30% of 250,880
                             pilot_contexts=4000, eval_contexts=2000, pilot_eval_contexts=96)


def learned(setting: t3.Setting, budget: int, seed: int) -> dict:
    """T3's learned thresholds under one multiplier, with the settings T3 chose."""
    return t3.config("M-dual", budget, seed, step_size=STEP_SIZE, proportional_gain=PROPORTIONAL_GAIN, lr=LR, setting=setting)


def timing_configs(setting: t3.Setting = QWEN15) -> list[dict]:
    out = []
    for contexts in (8, 4):
        c = learned(setting, setting.budgets[0], 42)
        arm = f"M-timing-b{contexts}"
        c["run"].update({"name": f"{setting.test}-{arm}-K{setting.budgets[0]}-s42", "arm": arm})
        c["data"]["batch_contexts"] = contexts
        c["optim"]["train_contexts"] = 500 * contexts
        c["eval"] = {"split": "val", "contexts": setting.pilot_eval_contexts, "batch_contexts": contexts, "spliced_loss": False}
        out.append(c)
    return out
