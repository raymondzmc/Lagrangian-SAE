"""The layerwise comparison with transcoders (12 Dec): configs for the quick test on Qwen3-0.6B.

Question: with one MLP layer replaced at a time and both sides trained on that layer's reconstruction alone, on the
same tokens and scored at the same count, how does the neuron basis (our learned thresholds, top-k neurons, the
tracked cut-off, each with the trained correction) compare with a skip transcoder?

- **Our arms** are the reported Qwen3-0.6B configs at 64 a layer (``TEMPLATES``) with three changes and nothing
  else: ``loss: fvu`` on ``LAYERS`` (reconstruction alone, each layer by itself, no KL); the method's one
  multiplier on the total count becomes one a layer, each holding its layer at K; and the number of training
  contexts. Probe, snapshots and threshold averaging are off (they read the all-layers KL).
- **The transcoder** is one dictionary a layer from the MLP's input after its norm to the MLP's output, ReLU then
  TopK with exactly K latents a token, 16 times the residual width (Qwen-Scope's ratio), an auxiliary loss for dead
  latents at 1/32 (Qwen-Scope), an affine skip from the input (Gemma Scope 2; it mirrors our correction's bypass),
  and otherwise the settings of this repository's GPT-2 transcoder runs (``configs/t1/t1-tc-TopK-*``): Adam at
  5e-4, cosine, clip at 10, unit-mean-square normalisation, raw squared error.

Both sides read the same token file in the same order, train on ``CONTEXTS`` contexts of it, and are scored on
the same first ``EVAL_CONTEXTS`` test rows by the same definitions (``evaluation.mask.evaluate_layer`` and
``evaluation.metrics.evaluate``; ``tests/test_layerwise.py`` checks that they agree).
"""

import copy
from pathlib import Path

import yaml

TEST = "lw06"
LAYERS = (4, 12, 23)       # fixed before any run: an early layer past the first three, the layer where our own
                           # reconstruction error is highest (12) and the one where it is lowest (23)
BUDGET = 64                # neurons, or latents, kept a token in a layer
SEED = 42
CONTEXTS = 80_000          # of 256 tokens: 20.4M scored tokens for every arm (twice our arms' usual 40,000)
EVAL_CONTEXTS = 1000       # test rows 41,000 to 42,000
WIDTH_RATIO = 16           # transcoder latents over the residual width (Qwen-Scope: 32K on Qwen3-1.7B)
D_MODEL = 1024             # Qwen3-0.6B
DEAD_TOKENS = 1_000_000    # a latent silent for this many tokens is dead (10M in runs of 307M tokens)

TEMPLATES = {
    "method": "configs/improve-r6/il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42.yaml",
    "topk": "configs/improve-b4/il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42.yaml",
    "cutoff": "configs/improve-cutoff/il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42.yaml",
}
TRANSCODER_TEMPLATE = "configs/t1/t1-tc-TopK-k16-s1.yaml"


def _read(path: str, root: Path) -> dict:
    return yaml.safe_load((root / path).read_text())


def _tag(contexts: int) -> str:
    """Nothing for the quick test's budget (its run names stand as they are), else the contexts in thousands."""
    return "" if contexts == CONTEXTS else f"-c{round(contexts / 1000)}k"


def neuron_config(arm: str, root: Path = Path("."), contexts: int = CONTEXTS) -> dict:
    """One of our arms, all of ``LAYERS`` in one run (each layer is trained by itself; they share the model's pass)."""
    config = copy.deepcopy(_read(TEMPLATES[arm], root))
    n_layers = 28
    budget = config["trainable"]["mask"].get("initial_active")
    per_layer = config["trainable"]["mask"]["k"][0] if budget is None else budget / n_layers
    if per_layer != BUDGET:
        raise ValueError(f"{TEMPLATES[arm]} keeps {per_layer} a layer, not {BUDGET}")
    config["run"].update({"name": f"{TEST}-{arm}{_tag(contexts)}-K{BUDGET}-s{SEED}", "test": TEST,
                          "arm": f"{arm}{_tag(contexts)}", "seed": SEED})
    config["trainable"].update({"loss": "fvu", "layers": list(LAYERS)})
    if "average_from_step" in config["trainable"]["mask"]:
        config["trainable"]["mask"]["average_from_step"] = None
    terms = config["objective"]["terms"]
    if terms:  # the method: its multiplier on the total count becomes one a layer, each at the layer's budget
        (term,) = terms
        config["objective"]["terms"] = [{**copy.deepcopy(term), "count": f"active_l{layer}", "target": float(BUDGET)}
                                        for layer in LAYERS]
    config["optim"]["train_contexts"] = contexts
    config["log"] = {"every_steps": 10, "checkpoint_every_steps": None}
    config["eval"].update({"contexts": EVAL_CONTEXTS})
    return config


def transcoder_config(layer: int, root: Path = Path("."), contexts: int = CONTEXTS, activation: str = "topk",
                      centred: bool = False, lr: float | None = None) -> dict:
    """One layer's skip transcoder. ``centred`` (the fair transcoder of 13 Dec): the input has its mean subtracted
    before the encoder and the output bias starts at the mean output. ``activation``: "topk", or "batchtopk" (K a
    token on average over the batch in training, one threshold at inference, scaled at scoring so that the mean
    count on the validation rows is exactly K, as for our threshold masks). ``lr``: another rate than the recipe's."""
    config = copy.deepcopy(_read(TRANSCODER_TEMPLATE, root))
    ours = _read(TEMPLATES["topk"], root)
    width = WIDTH_RATIO * D_MODEL
    kind = {"topk": "topk", "batchtopk": "btopk"}[activation]
    arm = f"tc-{kind}{'-ctr' if centred else ''}{'' if lr is None else f'-lr{lr:g}'}-w{width}"
    config["run"].update({"name": f"{TEST}-{arm}-L{layer}{_tag(contexts)}-K{BUDGET}-s{SEED}", "test": TEST,
                          "arm": f"{arm}{_tag(contexts)}", "seed": SEED})
    config["model"] = copy.deepcopy(ours["model"])
    config["site"] = {"input": f"blocks.{layer}.ln2.hook_normalized", "target": f"blocks.{layer}.hook_mlp_out"}
    config["data"] = {**copy.deepcopy(ours["data"]), "batch_contexts": 16}
    gate = {"kind": "topk", "k": BUDGET}
    if activation == "batchtopk":  # the running threshold as in this repository's BatchTopK runs
        gate = {"kind": "batchtopk", "k": BUDGET, "threshold_momentum": 0.999, "threshold_start_step": 1000}
    config["trainable"].update({"n_latents": width, "activation": gate, "skip": True})
    config["trainable"]["aux"]["dead_tokens"] = DEAD_TOKENS
    if centred:
        config["trainable"].update({"input_bias": "mean", "bias_init": "mean"})
    steps = contexts // config["data"]["batch_contexts"]
    template_steps = 300_000 // 8
    config["optim"].update({"train_contexts": contexts,
                            "warmup_steps": round(config["optim"]["warmup_steps"] * steps / template_steps)})
    if lr is not None:
        config["optim"]["lr"] = lr
    config["eval"].update({"contexts": EVAL_CONTEXTS, "batch_contexts": ours["eval"]["batch_contexts"]})
    if activation == "batchtopk":
        config["eval"]["matched"] = {"target_l0": float(BUDGET), "split": "val", "contexts": 400, "tolerance": 0.001}
    return config


def quick_configs(root: Path = Path(".")) -> list[dict]:
    return [neuron_config(arm, root) for arm in TEMPLATES] + [transcoder_config(layer, root) for layer in LAYERS]


FULL_CONTEXTS = 296_992    # every training row of the token file (297,000) in whole batches of 16: 75.7M scored tokens
LOWER_RATE = 2e-4          # one more rate for the transcoder, at the layer where the quick test's lost most latents


def fair_configs(root: Path = Path(".")) -> list[dict]:
    """The fair transcoder (13 Dec), on the same three layers at the same count: every arm on all the training
    rows; the transcoder with its input centred (what the quick test's lacked), as TopK and as BatchTopK, and at
    layer 12 also at a lower rate. The method and top-k neurons are the quick test's configs with more contexts;
    the tracked cut-off is not repeated (it is not in the rule; its quick-test run stands)."""
    ours = [neuron_config(arm, root, FULL_CONTEXTS) for arm in ("method", "topk")]
    transcoders = [transcoder_config(layer, root, FULL_CONTEXTS, activation, centred=True)
                   for activation in ("topk", "batchtopk") for layer in LAYERS]
    return ours + transcoders + [transcoder_config(12, root, FULL_CONTEXTS, "topk", centred=True, lr=LOWER_RATE)]
