"""The improvement loop of 27 Nov (plans/archive/2026-11-27-improvement-loop.md): its runs' configs.

Every run is one of the plan of 25 Nov's Qwen3 arms, or a variant of one, with the probe on
(``lsae.training.probe``): the last 8 validation contexts are the probe batch, the 592 before them are scored at
exactly K at the end (``validation_at_k``, what the loop chooses on; the first 400 validation contexts solve the
scale, as the matched scoring does), and five log-spaced snapshots are kept on the machine. Runs are named
``il06-<arm>-K<K>-s<seed>`` (``il17`` on Qwen3-1.7B), so none shares a name with a run of the earlier plans.

Round 1 is the diagnosis: the three arms of the report of 26 Nov again with the probe, and at 5% the runs that
separate the explanations in the round log.
"""

import copy
import json
from pathlib import Path

from lsae.experiments import neurons
from lsae.experiments.neurons import JOINT, LEARNED, SLOW_RATE
from lsae.training.probe import snapshot_fractions

SETTINGS = {"il05": neurons.SETTINGS["nq"], "il06": neurons.QWEN3_06, "il17": neurons.QWEN3_17, "il8": neurons.QWEN3_8, "il14": neurons.QWEN3_14}
OLD = {"il05": "nq", "il06": "nq06", "il17": "nq17", "il8": "nq8", "il14": "nq14"}                  # the test whose finished runs a start or a reference comes from
PROBE_CONTEXTS = 8
# Qwen3-1.7B trains on 2 contexts at a time (4 do not fit a 24 GB card with the correction): its probe batch is 4
# contexts, so that the probe's two half-batch gradients are taken on 2 contexts each
PROBE_BY_TEST = {"il17": 4, "il8": 4, "il14": 2}
DEEP_POINTS = 14
SEED = neurons.SEEDS[0]
# what the report of 26 Nov kept on Qwen3-0.6B, by K: the mask's rate and the correction's
KEPT_06 = {868: (0.1, 1e-4), 4312: (0.1, 1e-4), 8596: (SLOW_RATE, 1e-5), 25816: (SLOW_RATE, 1e-5)}


def probed(c: dict, test: str, arm: str, reference: str | None = None) -> dict:
    """``c`` as a run of the loop: renamed, the probe on, snapshots at five log-spaced steps."""
    c = copy.deepcopy(c)
    setting = SETTINGS[test]
    k = round(c["eval"]["matched"]["target_l0"])
    c["run"].update({"name": f"{test}-{arm}-K{k}-s{c['run']['seed']}", "test": test, "arm": arm})
    low, high = setting.val
    solve = c["eval"]["matched"]["contexts"]
    held = PROBE_BY_TEST.get(test, PROBE_CONTEXTS)
    c["log"]["probe"] = {"rows": [high - held, high], "deep_points": DEEP_POINTS,
                         "final_rows": [low + solve, high - PROBE_CONTEXTS],   # the same 592 rows on both models
                         "reference": None if reference is None else f"starts/{reference}"}
    trained = c["optim"].get("train_contexts", 0) > 0
    c["log"]["snapshot_at"] = snapshot_fractions(1 if trained else 0)
    return c


def old_name(test: str, arm: str, k: int, seed: int = SEED) -> str:
    return f"{OLD[test]}-{arm}-K{k}-s{seed}"


def mask_alone(test: str, k: int, rate: float) -> str:
    """The finished mask-alone run of 26 Nov at this cell and rate (a reference, or a start)."""
    return old_name(test, LEARNED if rate == neurons.LR else neurons.SLOW, k)


def baseline(test: str, k: int, seed: int, rate: float, arm: str = "topk-rcorr") -> dict:
    """Uniform top-k with the trained correction (re-mixing, bypass, offset), the correction trained at ``rate``."""
    return probed(neurons.config(f"topk-uniform+rcorr-{neurons.rate_tag(rate)}", SETTINGS[test], k, seed, lr=rate), test, arm)


def mask(test: str, k: int, seed: int, rate: float, arm: str = "mask") -> dict:
    c = neurons.config(LEARNED, SETTINGS[test], k, seed)
    c["optim"]["lr"] = rate
    return probed(c, test, arm)


def joint(test: str, k: int, seed: int, mask_rate: float, correction_rate: float, arm: str = "joint",
          form: str = "recon_skip") -> dict:
    """Thresholds and the correction trained together from the first step, the count held at K by the multiplier."""
    c = neurons.config(JOINT, SETTINGS[test], k, seed, lr=correction_rate)
    c["optim"]["lr"] = mask_rate
    c["trainable"]["correction"] = form
    return probed(c, test, arm, reference=mask_alone(test, k, mask_rate))


def frozen_mask(test: str, k: int, seed: int, mask_rate: float, correction_rate: float) -> dict:
    """The finished mask-alone run's thresholds, fixed, and the correction trained on top of them."""
    start = mask_alone(test, k, mask_rate)
    c = neurons.config("M-dual+rcorr", SETTINGS[test], k, seed, lr=correction_rate, start=start)
    return probed(c, test, "maskfrozen-rcorr", reference=start)


def top_k_variant(test: str, k: int, seed: int, rate: float, arm: str, per_layer: list[int] | None = None,
                  score: str | None = None, form: str = "recon_skip") -> dict:
    """The baseline with another fixed selection (an allocation across layers, a score, no neurons at all) or
    another form of the correction."""
    c = neurons.config(f"topk-uniform+rcorr-{neurons.rate_tag(rate)}", SETTINGS[test], k, seed, lr=rate)
    if per_layer is not None:
        if len(per_layer) != SETTINGS[test].n_layers:
            raise ValueError(f"{arm}: one count per layer, {len(per_layer)} given")
        c["trainable"]["mask"]["k"] = list(per_layer)
        c["eval"]["matched"]["target_l0"] = float(sum(per_layer))
    if score is not None:
        c["trainable"]["mask"].update({"score": score, "seed": seed})
    c["trainable"]["correction"] = form
    return probed(c, test, arm)


def allocation(final: dict, k: int) -> list[int]:
    """A finished run's kept count per layer at its matched scoring, as whole numbers that sum to ``k`` (the
    largest remainders are rounded up)."""
    shares = final["eval_matched"]["active_per_layer"]
    scaled = [v * k / sum(shares) for v in shares]
    whole = [int(v) for v in scaled]
    for layer in sorted(range(len(scaled)), key=lambda i: scaled[i] - whole[i], reverse=True)[:k - sum(whole)]:
        whole[layer] += 1
    return whole


def read_final(runs: Path, name: str) -> dict:
    return json.loads((Path(runs) / name / "final.json").read_text())


def timing_configs(test: str = "il06", n_steps: int = 100) -> list[dict]:
    """The full-size check before round 1: 100 steps of the three arms at 5% with the probe on, scored on a few
    contexts, so the probe's overhead and every file it writes are seen before a real run depends on them."""
    setting = SETTINGS[test]
    k = setting.budgets[1]
    out = []
    for c in (baseline(test, k, SEED, 1e-4, "topk-rcorr-check"), mask(test, k, SEED, neurons.LR, "mask-check"),
              joint(test, k, SEED, neurons.LR, 1e-4, "joint-check")):
        contexts = c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1)
        c["optim"]["train_contexts"] = n_steps * contexts
        c["trainable"]["mask"].pop("average_from_step", None)
        c["log"].update({"validate_at": [1.0], "snapshot_at": [1.0]})
        c["log"]["probe"]["final_rows"] = [setting.val[0] + 400, setting.val[0] + 464]
        c["eval"].update({"split": "val", "contexts": setting.pilot_eval_contexts})
        out.append(c)
    return out


def round1_configs(runs: Path, test: str = "il06") -> list[dict]:
    """The diagnosis, seed 42 (the round log says what each run separates):

    - at 1%, 5% and 30%: the tuned baseline, the mask alone and the joint arm of 26 Nov again, with the probe;
    - at 5%: the finished mask's thresholds fixed under a trained correction; the correction with no neuron kept;
      with 154 neurons a layer kept at random; the baseline and the joint arm with the bypass removed (re-mixing
      and offset only); top-k with the correction under the mask-alone run's and the joint run's split of K
      across layers.
    """
    setting = SETTINGS[test]
    out = []
    for k in (setting.budgets[0], setting.budgets[1], setting.budgets[3]):
        mask_rate, correction_rate = KEPT_06[k]
        out += [baseline(test, k, SEED, correction_rate), mask(test, k, SEED, mask_rate),
                joint(test, k, SEED, mask_rate, correction_rate)]
    k = setting.budgets[1]
    mask_rate, rate = KEPT_06[k]
    out.append(frozen_mask(test, k, SEED, mask_rate, rate))
    out.append(top_k_variant(test, 0, SEED, rate, "none-rcorr", per_layer=[0] * setting.n_layers))
    out.append(top_k_variant(test, k, SEED, rate, "random-rcorr", score="random"))
    out.append(top_k_variant(test, k, SEED, rate, "topk-remix", form="recon"))
    out.append(joint(test, k, SEED, mask_rate, rate, arm="joint-remix", form="recon"))
    for arm, source in (("topk-maskalloc-rcorr", mask_alone(test, k, mask_rate)), ("topk-jointalloc-rcorr", old_name(test, JOINT, k))):
        out.append(top_k_variant(test, k, SEED, rate, arm, per_layer=allocation(read_final(runs, source), k)))
    return out


# ----------------------------------------------------------------------------------- round 2

RATE_5 = 1e-4          # the correction's rate at 5% on Qwen3-0.6B, as the baseline's pilots chose it


def tag(rate: float) -> str:
    return f"lr{rate:g}"


def scaled(test: str, k: int, seed: int, scale_rate: float, correction_rate: float, arm: str,
           per_layer: list[int] | None = None, start: str | None = None) -> dict:
    """Per-layer top-k on a trained scale per neuron, trained with the correction: plain top-k at step 0, exactly
    its count at every token, no multiplier. ``start``: a finished baseline whose correction it takes over."""
    c = neurons.config(f"topk-uniform+rcorr-{neurons.rate_tag(correction_rate)}", SETTINGS[test], k, seed, lr=correction_rate)
    layers = SETTINGS[test].n_layers
    c["trainable"]["mask"] = {"kind": "topk_scaled", "k": list(per_layer) if per_layer is not None else [k // layers] * layers}
    c["trainable"].update({"train": "both", "correction_lr": float(correction_rate)})
    c["optim"]["lr"] = float(scale_rate)
    return warm(probed(c, test, arm), start)


def warm(c: dict, start: str | None) -> dict:
    """``c`` started from a finished run of this loop: its mask's off values and its trained correction."""
    if start is not None:
        c["run"]["init_from"] = f"starts/{start}"
        c["trainable"]["init_correction"] = True
    return c


def longer(c: dict, factor: int, arm: str) -> dict:
    """``c`` with ``factor`` times the steps (a second pass over the training contexts), renamed."""
    c = copy.deepcopy(c)
    c["optim"]["train_contexts"] *= factor
    c["optim"]["repeat"] = True
    n = c["optim"]["train_contexts"] // (c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1))
    if c["trainable"]["mask"].get("average_from_step") is not None:
        c["trainable"]["mask"]["average_from_step"] = n - round(neurons.AVERAGE_SHARE * n)
    k = round(c["eval"]["matched"]["target_l0"])
    c["run"].update({"name": f"{c['run']['test']}-{arm}-K{k}-s{c['run']['seed']}", "arm": arm})
    return c


def round2_configs(runs: Path, test: str = "il06") -> list[dict]:
    """Seed 42. At 5%: selections that start at magnitude ranking (a trained scale inside top-k at three rates, and
    under the joint run's split; one threshold a layer; thresholds in the layer's cut-off at two rates), the joint
    arm at two lower threshold rates, the baseline and the joint arm at twice the steps, and a warm start of the
    baseline and of the scaled top-k from the finished baseline. At 30%: top-k under the joint run's split."""
    setting = SETTINGS[test]
    k, k30 = setting.budgets[1], setting.budgets[3]
    out = [scaled(test, k, SEED, rate, RATE_5, f"scaled-{tag(rate)}") for rate in (0.003, 0.01, 0.03)]
    split = allocation(read_final(runs, f"{test}-joint-K{k}-s{SEED}"), k)
    out.append(scaled(test, k, SEED, 0.01, RATE_5, "scaled-jointalloc-lr0.01", per_layer=split))
    one_a_layer = joint(test, k, SEED, neurons.LR, RATE_5, arm="joint-layerthr")
    one_a_layer["trainable"]["mask"]["per"] = "layer"
    out.append(one_a_layer)
    for rate in (0.02, 0.005):
        c = joint(test, k, SEED, rate, RATE_5, arm=f"joint-cut-{tag(rate)}")
        c["trainable"]["mask"]["units"] = "layer_cut"
        out.append(c)
    out += [joint(test, k, SEED, rate, RATE_5, arm=f"joint-thr{rate:g}") for rate in (0.03, 0.01)]
    out.append(longer(baseline(test, k, SEED, RATE_5), 2, "topk-rcorr-10k"))
    out.append(longer(joint(test, k, SEED, neurons.LR, RATE_5), 2, "joint-10k"))
    start = f"{test}-topk-rcorr-K{k}-s{SEED}"
    out.append(warm(baseline(test, k, SEED, RATE_5, arm="topk-rcorr-warm"), start))
    out.append(scaled(test, k, SEED, 0.01, RATE_5, "scaled-warm-lr0.01", start=start))
    split30 = allocation(read_final(runs, f"{test}-joint-K{k30}-s{SEED}"), k30)
    out.append(top_k_variant(test, k30, SEED, KEPT_06[k30][1], "topk-jointalloc-rcorr", per_layer=split30))
    return out


def shortened(c: dict, n_steps: int = 100) -> dict:
    """``c`` as a full-size check: ``n_steps`` steps, scored on a few validation contexts, named ``...-check``."""
    c = copy.deepcopy(c)
    setting = SETTINGS[c["run"]["test"]]
    contexts = c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1)
    c["optim"]["train_contexts"] = n_steps * contexts
    c["optim"].pop("repeat", None)
    c["trainable"]["mask"].pop("average_from_step", None)
    c["log"].update({"validate_at": [1.0], "snapshot_at": [1.0]})
    c["log"]["probe"]["final_rows"] = [setting.val[0] + 400, setting.val[0] + 464]
    c["eval"].update({"split": "val", "contexts": setting.pilot_eval_contexts})
    k = round(c["eval"]["matched"]["target_l0"])
    arm = c["run"]["arm"] + "-check"
    c["run"].update({"name": f"{c['run']['test']}-{arm}-K{k}-s{c['run']['seed']}", "arm": arm})
    return c


def check2_configs(runs: Path) -> list[dict]:
    """Round 2's new kinds of run at full size for 100 steps: a scale inside top-k, thresholds in the layer's
    cut-off, one threshold a layer, and a warm start from the finished baseline."""
    wanted = ("scaled-lr0.01", "joint-cut-lr0.02", "joint-layerthr", "scaled-warm-lr0.01")
    return [shortened(c) for c in round2_configs(runs) if c["run"]["arm"] in wanted]


# ----------------------------------------------------------------------------------- Amendment 1: counts per layer; part B

COUNTS = (32, 64, 128, 256)     # neurons kept per layer per token; K is the count times the number of layers
MAIN = 64
GRID = (3e-5, 1e-4, 3e-4)       # the correction's rate, the same three values for every arm and batch level
LEVELS = (1, 4)                 # batches of 8 contexts whose gradients make one update
WARMUP_CONTEXTS = 800           # the warm-up in contexts read (100 updates of 8 contexts, as every run before)


def k_for(test: str, count: int) -> int:
    return count * SETTINGS[test].n_layers


def share_of_layer(test: str, count: int) -> float:
    return count / SETTINGS[test].n_neurons


def at_level(c: dict, level: int, budget: int = 1) -> dict:
    """``c`` with ``level`` batches of 8 contexts an update and ``budget`` times the contexts read; the warm-up
    stays 800 contexts, so every level and budget warms up over the same text."""
    c = copy.deepcopy(c)
    contexts = c["data"]["batch_contexts"]
    c["optim"]["accumulate"] = level
    c["optim"]["warmup_steps"] = max(1, WARMUP_CONTEXTS // (contexts * level))
    c["optim"]["train_contexts"] = SETTINGS[c["run"]["test"]].train_contexts * budget
    if budget > 1:
        c["optim"]["repeat"] = True
    n = c["optim"]["train_contexts"] // (contexts * level)
    if c["trainable"]["mask"].get("average_from_step") is not None:
        c["trainable"]["mask"]["average_from_step"] = n - round(neurons.AVERAGE_SHARE * n)
    return c


def named(c: dict, arm: str, seed: int | None = None, order: int | None = None) -> dict:
    """``c`` renamed, with its seed and its data order set apart when given (they are one number in every earlier run)."""
    c = copy.deepcopy(c)
    if seed is not None:
        c["run"]["seed"] = seed
    if order is not None:
        c["data"]["order_seed"] = order
    k = round(c["eval"]["matched"]["target_l0"])
    c["run"].update({"name": f"{c['run']['test']}-{arm}-K{k}-s{c['run']['seed']}", "arm": arm})
    return c


def setup_wave1(test: str = "il06") -> list[dict]:
    """Part B, first wave, on Qwen3-0.6B:

    - B3: the baseline at 64 a layer at both batch levels and the three rates, the same contexts read;
    - B1: the baseline and the joint arm at 64 a layer (rate 1e-4, 8 contexts an update), each again with only the
      seed changed and with only the data order changed;
    - the mask alone at 64 a layer at its two rates, to choose the thresholds' rate for B4;
    - B6: the baseline at 32, 128 and 256 a layer (rate 1e-4).
    """
    k = k_for(test, MAIN)
    out = []
    for level in LEVELS:
        for rate in GRID:
            arm = f"topk-rcorr-{tag(rate)}" if level == 1 else f"topk-rcorr-acc{level}-{tag(rate)}"
            out.append(named(at_level(baseline(test, k, SEED, rate), level), arm))
    base = at_level(baseline(test, k, SEED, 1e-4), 1)
    out += [named(base, "topk-rcorr-lr0.0001-seedonly", seed=0, order=SEED), named(base, "topk-rcorr-lr0.0001-order0", order=0)]
    both = at_level(joint(test, k, SEED, neurons.LR, 1e-4), 1)
    both["log"]["probe"]["reference"] = None   # no mask-alone run exists at this count to compare the kept set with
    out += [named(both, "joint-lr0.0001"), named(both, "joint-lr0.0001-seedonly", seed=0, order=SEED), named(both, "joint-lr0.0001-order0", order=0)]
    out += [at_level(mask(test, k, SEED, rate, arm=f"mask-thr{rate:g}"), 1) for rate in (neurons.LR, SLOW_RATE)]
    out += [named(at_level(baseline(test, k_for(test, count), SEED, 1e-4), 1), "topk-rcorr-lr0.0001") for count in COUNTS if count != MAIN]
    return out


# ----------------------------------------------------------------------------------- fresh text for the longer runs (B4)

# The same OpenWebText stream tokenised further: 300,000 contexts of 256 tokens, of which rows 0 to 43,000 are the
# file every earlier Qwen run read (so validation and test rows are the same text). Rows 43,000 on are contexts no
# run before 28 Nov has seen. Built by scripts/build_tokens.py --from-file ... --contexts 300000 (the GPT-2 file's
# 303,000 rows give 302,999 contexts of 256 Qwen tokens; 300,000 leaves a margin).
FRESH_FILE = "data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy"
# built on 28 Nov; its first 43,000 rows are the old file's row for row, and no later row is a validation or test row
FRESH_SHA256 = "f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c57d5cbea"
FRESH_MORE = (43000, 300000)


def fresh(c: dict, budget: int = 1) -> dict:
    """``c`` on the extended token file: the training pool is the old 40,000 contexts and the 257,000 new ones, and
    the run reads ``budget`` times 40,000 of them, each once (the pool holds 7.4 times the old budget)."""
    if FRESH_SHA256 is None:
        raise RuntimeError("the extended token file's hash is not pinned yet")
    c = copy.deepcopy(c)
    c["data"].update({"token_file": FRESH_FILE, "token_sha256": FRESH_SHA256, "train_more": list(FRESH_MORE)})
    c["optim"]["train_contexts"] = SETTINGS[c["run"]["test"]].train_contexts * budget
    pool = (c["data"]["train"][1] - c["data"]["train"][0]) + (FRESH_MORE[1] - FRESH_MORE[0])
    c["optim"]["repeat"] = c["optim"]["train_contexts"] > pool
    n = c["optim"]["train_contexts"] // (c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1))
    if c["trainable"]["mask"].get("average_from_step") is not None:
        c["trainable"]["mask"]["average_from_step"] = n - round(neurons.AVERAGE_SHARE * n)
    return c


BUDGETS = (1, 2, 4)     # times 40,000 contexts read; 8 only if a run at 4 is still improving (Amendment 1, B4)


def curve_arm(arm: str, budget: int, rate: float) -> str:
    return f"{arm}-fresh-b{budget}-{tag(rate)}"


def curves_configs(level: int, mask_rate: float, test: str = "il06", budgets=BUDGETS, rates=GRID) -> list[dict]:
    """Part B4 on Qwen3-0.6B at 64 a layer: top-k with the correction and the mask with the correction, each at
    the three rates of the correction and at every budget, on the extended token file (every context read once).
    ``level``: batches of 8 contexts an update, as B3 chose. ``mask_rate``: the thresholds' rate, as the mask alone
    chose it at this count."""
    k = k_for(test, MAIN)
    out = []
    for budget in budgets:
        for rate in rates:
            base = fresh(at_level(baseline(test, k, SEED, rate), level), budget)
            out.append(named(base, curve_arm("topk-rcorr", budget, rate)))
            both = joint(test, k, SEED, mask_rate, rate)
            both["log"]["probe"]["reference"] = None
            out.append(named(fresh(at_level(both, level), budget), curve_arm("joint", budget, rate)))
    return out


def level_check_config(test: str = "il06") -> dict:
    """B3's one further run: the larger batch at the next rate up, because its best rate was the highest tried."""
    return named(at_level(baseline(test, k_for(test, MAIN), SEED, 1e-3), 4), "topk-rcorr-acc4-lr0.001")


POOL = 40000 + (FRESH_MORE[1] - FRESH_MORE[0])     # 297,000 training contexts on the extended file


def whole_pool(c: dict, arm: str) -> dict:
    """``c`` (already on the extended file) reading every context of the pool once: 7.4 times the old budget, the
    most that can be read without reading a context twice. Stands in for B4's "8 times"."""
    c = copy.deepcopy(c)
    c["optim"]["train_contexts"] = POOL
    c["optim"]["repeat"] = False
    n = POOL // (c["data"]["batch_contexts"] * c["optim"].get("accumulate", 1))
    if c["trainable"]["mask"].get("average_from_step") is not None:
        c["trainable"]["mask"]["average_from_step"] = n - round(neurons.AVERAGE_SHARE * n)
    return named(c, arm)


def long_curves_configs(level: int, mask_rate: float, rates=(3e-5, 1e-4), test: str = "il06") -> list[dict]:
    """B4's last leg at 64 a layer: both arms at their best rate and a second one, every context of the pool once."""
    k = k_for(test, MAIN)
    out = []
    for rate in rates:
        out.append(whole_pool(fresh(at_level(baseline(test, k, SEED, rate), level)), f"topk-rcorr-fresh-b7-{tag(rate)}"))
        both = joint(test, k, SEED, mask_rate, rate)
        both["log"]["probe"]["reference"] = None
        out.append(whole_pool(fresh(at_level(both, level)), f"joint-fresh-b7-{tag(rate)}"))
    return out


def reference_configs(level: int, mask_rate: float, test: str = "il06") -> list[dict]:
    """The two existing arms where the final comparison will need them, at 40,000 fresh contexts (no new method):
    the three rates at 128 a layer, seeds 0 and 1 at 64 a layer (seed and data order change together, as in every
    three-seed comparison before), and 32 and 256 a layer at 1e-4."""
    out = []

    def pair(count: int, rate: float, seed: int) -> list[dict]:
        k = k_for(test, count)
        both = joint(test, k, seed, mask_rate, rate)
        both["log"]["probe"]["reference"] = None
        return [named(fresh(at_level(baseline(test, k, seed, rate), level)), curve_arm("topk-rcorr", 1, rate)),
                named(fresh(at_level(both, level)), curve_arm("joint", 1, rate))]

    for rate in GRID:
        out += pair(128, rate, SEED)
    for seed in neurons.SEEDS[1:]:
        out += pair(MAIN, 1e-4, seed)
    for count in (32, 256):
        out += pair(count, 1e-4, SEED)
    return out


# ----------------------------------------------------------------------------------- round 3: candidates at 64 a layer

FLOOR = 0.1     # the cosine schedule's floor as a share of the rate: where a finished run's correction rate stands


def split_arm(test: str, k: int, seed: int, rate: float, correction_rate: float, arm: str, learn_scale: bool) -> dict:
    """Candidates D1 and D2 of Amendment 1: each layer keeps the top of its own ranking (magnitude times a per-neuron
    scale; the scales stay 1 when ``learn_scale`` is off), the number it keeps moved by one trained shift a layer,
    the total held at K by the joint arm's multiplier, whole counts that sum to K at inference."""
    c = neurons.config(f"topk-uniform+rcorr-{neurons.rate_tag(correction_rate)}", SETTINGS[test], k, seed, lr=correction_rate)
    layers = SETTINGS[test].n_layers
    c["trainable"]["mask"] = {"kind": "topk_scaled", "k": [k // layers] * layers, "learn_split": True, "learn_scale": learn_scale}
    c["trainable"].update({"train": "both", "correction_lr": float(correction_rate)})
    c["optim"]["lr"] = float(rate)
    c["objective"] = copy.deepcopy(neurons.config(JOINT, SETTINGS[test], k, seed, lr=correction_rate)["objective"])
    return probed(c, test, arm)


def continued(c: dict, start: str, correction_rate: float, order: int) -> dict:
    """``c`` (on the extended file) started from a finished baseline's correction and trained at a constant rate, the
    correction at the floor the first run ended on, over contexts in another order: no second warm-up (round 2's
    warm start gained nothing because it warmed the rate up again)."""
    c = warm(copy.deepcopy(c), start)
    c["optim"]["schedule"] = "constant"
    floor = float(correction_rate) * FLOOR
    if c["trainable"].get("correction_lr") is not None:
        c["trainable"]["correction_lr"] = floor
    else:
        c["optim"]["lr"] = floor
    c["data"]["order_seed"] = order
    return c


def round3_configs(test: str = "il06") -> list[dict]:
    """Seed 42, 64 a layer, 40,000 fresh contexts, 8 contexts an update, the correction at 1e-4 (part B's set-up).
    From the start: thresholds in the layer's cut-off at two rates; one threshold a layer; the learned split alone
    (D2) at two rates. From the finished baseline, 40,000 more contexts at a constant rate: the baseline itself,
    the learned split alone, and the split with a scale per neuron (D1) at two rates."""
    k = k_for(test, MAIN)
    rate = 1e-4
    out = []
    for thr in (0.005, 0.002):
        c = joint(test, k, SEED, thr, rate, arm=f"joint-cut-thr{thr:g}")
        c["trainable"]["mask"]["units"] = "layer_cut"
        c["log"]["probe"]["reference"] = None
        out.append(named(fresh(at_level(c, 1)), f"joint-cut-thr{thr:g}-fresh-b1"))
    one = joint(test, k, SEED, neurons.LR, rate, arm="joint-layerthr")
    one["trainable"]["mask"]["per"] = "layer"
    one["log"]["probe"]["reference"] = None
    out.append(named(fresh(at_level(one, 1)), "joint-layerthr-fresh-b1"))
    for lr in (0.01, 0.03):
        out.append(named(fresh(at_level(split_arm(test, k, SEED, lr, rate, "split", learn_scale=False), 1)), f"split-{tag(lr)}-fresh-b1"))
    start = f"{test}-topk-rcorr-fresh-b1-{tag(rate)}-K{k}-s{SEED}"
    order = SEED + 1
    out.append(named(continued(fresh(at_level(baseline(test, k, SEED, rate), 1)), start, rate, order), "topk-rcorr-cont"))
    out.append(named(continued(fresh(at_level(split_arm(test, k, SEED, 0.01, rate, "split", learn_scale=False), 1)), start, rate, order), "split-cont-lr0.01"))
    for lr in (0.001, 0.003):
        out.append(named(continued(fresh(at_level(split_arm(test, k, SEED, lr, rate, "split", learn_scale=True), 1)), start, rate, order), f"scaled-split-cont-{tag(lr)}"))
    return out


# ----------------------------------------------------------------------------------- round 4: confirming the cut-off thresholds


def cut_arm(test: str, count: int, seed: int, thr: float, rate: float = 1e-4) -> dict:
    """The joint arm with thresholds measured in the layer's cut-off (all starting at 1), on part B's set-up."""
    c = joint(test, k_for(test, count), seed, thr, rate, arm="joint-cut")
    c["trainable"]["mask"]["units"] = "layer_cut"
    c["log"]["probe"]["reference"] = None
    return named(fresh(at_level(c, 1)), f"joint-cut-thr{thr:g}-fresh-b1")


def half_batches(c: dict, arm: str) -> dict:
    """``c`` with each update made of two batches of half the contexts, the count's penalty applied to each half: how
    every Qwen3-1.7B run is trained (a full batch does not fit a 24 GB card there). The same contexts an update."""
    c = copy.deepcopy(c)
    contexts = c["data"]["batch_contexts"] // 2
    c["data"]["batch_contexts"] = contexts
    c["optim"]["accumulate"] = 2 * c["optim"].get("accumulate", 1)
    c["trainable"]["calibration_batches"] = 128 // contexts   # the same 128 calibration contexts
    return named(c, arm)


def round4_configs(test: str = "il06") -> list[dict]:
    """After round 3's first result (cut-off thresholds at rate 0.005: 16.8% below the baseline at seed 42, 64 a
    layer): seeds 0 and 1 at 64; the rate 0.01 at 64; three seeds at 128 with the baseline's seeds 0 and 1 there;
    32 and 256 a layer at seed 42; and the old joint arm trained in half batches, for Qwen3-1.7B's set-up."""
    out = [cut_arm(test, MAIN, seed, 0.005) for seed in neurons.SEEDS[1:]]
    out.append(cut_arm(test, MAIN, SEED, 0.01))
    out += [cut_arm(test, 128, seed, 0.005) for seed in neurons.SEEDS]
    for seed in neurons.SEEDS[1:]:
        k = k_for(test, 128)
        out.append(named(fresh(at_level(baseline(test, k, seed, 1e-4), 1)), curve_arm("topk-rcorr", 1, 1e-4)))
    out += [cut_arm(test, count, SEED, 0.005) for count in (32, 256)]
    old = joint(test, k_for(test, MAIN), SEED, neurons.LR, 1e-4)
    old["log"]["probe"]["reference"] = None
    out.append(half_batches(fresh(at_level(old, 1)), "joint-halfbatch-fresh-b1"))
    return out


# ----------------------------------------------------------------------------------- round 5: closing the gap at 128 a layer


def cut_variant(test: str, count: int, seed: int, thr: float, arm: str, rate: float = 1e-4, two_sided: bool = False,
                bandwidth: float | None = None, budget: int = 1) -> dict:
    """The kept form (thresholds in the layer's cut-off) with one thing changed: ``two_sided`` holds the count at K
    from both sides (a signed multiplier on the relative distance from K, in place of one that only bounds the count
    from above); ``bandwidth`` is the kernel's width; ``rate`` the correction's rate; ``budget`` times 40,000 contexts."""
    c = joint(test, k_for(test, count), seed, thr, rate, arm="joint-cut")
    c["trainable"]["mask"]["units"] = "layer_cut"
    if bandwidth is not None:
        c["trainable"]["mask"]["bandwidth"] = float(bandwidth)
    if two_sided:
        term = c["objective"]["terms"][0]
        term["penalty"] = {"kind": "relative"}
        term["controller"]["signed"] = True
    c["log"]["probe"]["reference"] = None
    return named(fresh(at_level(c, 1), budget), arm)


def round5_configs(test: str = "il06") -> list[dict]:
    """Seed 42. At 128 a layer, where the kept form is 13% below the baseline: the two-sided count at thresholds'
    rates 0.005 and 0.002; the rates 0.01 and 0.0025 with the old control; kernel widths 0.5 and 0.1; the
    correction at 3e-5 and 3e-4. At 64 a layer: the two-sided count at both rates, and the kept form at 160,000
    contexts."""
    out = []
    for thr in (0.005, 0.002):
        out.append(cut_variant(test, 128, SEED, thr, f"joint-cut-eq-thr{thr:g}-fresh-b1", two_sided=True))
    for thr in (0.01, 0.0025):
        out.append(cut_variant(test, 128, SEED, thr, f"joint-cut-thr{thr:g}-fresh-b1"))
    for width in (0.5, 0.1):
        out.append(cut_variant(test, 128, SEED, 0.005, f"joint-cut-bw{width:g}-thr0.005-fresh-b1", bandwidth=width))
    for rate in (3e-5, 3e-4):
        out.append(cut_variant(test, 128, SEED, 0.005, f"joint-cut-thr0.005-corr{rate:g}-fresh-b1", rate=rate))
    for thr in (0.005, 0.002):
        out.append(cut_variant(test, MAIN, SEED, thr, f"joint-cut-eq-thr{thr:g}-fresh-b1", two_sided=True))
    out.append(cut_variant(test, MAIN, SEED, 0.005, "joint-cut-thr0.005-fresh-b4", budget=4))
    return out


# ----------------------------------------------------------------------------------- Qwen3-1.7B: its set-up first


def setup17_configs(test: str = "il17") -> list[dict]:
    """The set-up checks again on the second model (the skill: whenever the model changes), no new method: the
    baseline's three rates at 64 and at 128 a layer, and at 64 the baseline again with only the data order changed.
    20,000 fresh contexts: 5,000 updates of two half-batches of 2 contexts, as every Qwen3-1.7B run of this project."""
    out = []
    for count in (MAIN, 128):
        for rate in GRID:
            out.append(named(fresh(baseline(test, k_for(test, count), SEED, rate)), curve_arm("topk-rcorr", 1, rate)))
    out.append(named(fresh(baseline(test, k_for(test, MAIN), SEED, 1e-4)), "topk-rcorr-fresh-b1-lr0.0001-order0", order=0))
    # the extension after the first seven (3e-5 was the best rate at 128 a layer, at the grid's edge, and the data
    # order moved the run at 1e-4 by 4.7%): one rate lower at both counts, and the second data order at 3e-5
    for count in (MAIN, 128):
        out.append(named(fresh(baseline(test, k_for(test, count), SEED, 1e-5)), curve_arm("topk-rcorr", 1, 1e-5)))
        out.append(named(fresh(baseline(test, k_for(test, count), SEED, 3e-5)), "topk-rcorr-fresh-b1-lr3e-05-order0", order=0))
    return out


def check17_configs(test: str = "il17") -> list[dict]:
    """100 steps of the baseline and of the kept form on Qwen3-1.7B with the probe on: the full-size check."""
    k = k_for(test, MAIN)
    kept = joint(test, k, SEED, 0.005, 1e-4, arm="joint-cut")
    kept["trainable"]["mask"]["units"] = "layer_cut"
    kept["log"]["probe"]["reference"] = None
    return [shortened(named(fresh(baseline(test, k, SEED, 1e-4)), "topk-rcorr-fresh")),
            shortened(named(fresh(kept), "joint-cut-thr0.005-fresh"))]


# ----------------------------------------------------------------------------------- round 6: the kernel's width


def round6_configs(test: str = "il06") -> list[dict]:
    """After round 5 (a kernel width of 0.5 is 2.1% better than 0.2 at 128 a layer on validation, the one clear gain
    of that round): the width 1.0 at 128; the width 0.5 with the correction at 3e-5, and with the thresholds at 0.01
    (the two changes round 5 left inconclusive), at 128; the width 0.5 on seeds 0 and 1 at 128, on three seeds at
    64, and at 32 and 256; and at 64 the cut-off thresholds left untrained under a trained correction (the
    remove-one ablation of the thresholds' training)."""
    w = 0.5
    out = [cut_variant(test, 128, SEED, 0.005, "joint-cut-bw1-thr0.005-fresh-b1", bandwidth=1.0),
           cut_variant(test, 128, SEED, 0.005, "joint-cut-bw0.5-thr0.005-corr3e-05-fresh-b1", bandwidth=w, rate=3e-5),
           cut_variant(test, 128, SEED, 0.01, "joint-cut-bw0.5-thr0.01-fresh-b1", bandwidth=w)]
    out += [cut_variant(test, 128, seed, 0.005, "joint-cut-bw0.5-thr0.005-fresh-b1", bandwidth=w) for seed in neurons.SEEDS[1:]]
    out += [cut_variant(test, MAIN, seed, 0.005, "joint-cut-bw0.5-thr0.005-fresh-b1", bandwidth=w) for seed in neurons.SEEDS]
    out += [cut_variant(test, count, SEED, 0.005, "joint-cut-bw0.5-thr0.005-fresh-b1", bandwidth=w) for count in (32, 256)]
    frozen = cut_variant(test, MAIN, SEED, 0.005, "joint-cut-frozen-fresh-b1")
    frozen["trainable"]["train"] = "correction"       # the thresholds stay at the layer's cut-off; no multiplier acts on them
    frozen["trainable"]["correction_lr"] = None
    frozen["optim"]["lr"] = 1e-4
    frozen["objective"]["terms"] = []
    frozen["trainable"]["mask"]["average_from_step"] = None
    out.append(frozen)
    return out


# ----------------------------------------------------------------------------------- round 7: the other seeds at 32 and 256 a layer


def edge_baselines(test: str = "il06") -> list[dict]:
    """The baseline's seeds 0 and 1 at 32 and at 256 a layer ("not worse on average" there needs three seeds of both
    arms). They do not depend on which form of the method is kept, so they run while round 6 trains."""
    return [named(fresh(at_level(baseline(test, k_for(test, count), seed, 1e-4), 1)), curve_arm("topk-rcorr", 1, 1e-4))
            for count in (32, 256) for seed in neurons.SEEDS[1:]]


# ----------------------------------------------------------------------------------- Amendment 2: the frozen form and its two baselines


def _placed(c: dict, budget: int = 1) -> dict:
    """``c`` on the model's set-up: 8 contexts an update on Qwen3-0.6B (part B), two half-batches of 2 on Qwen3-1.7B
    (as its top-k set-up runs), fresh contexts read once."""
    return fresh(at_level(c, 1), budget) if c["run"]["test"] in ("il05", "il06") else fresh(c, budget)


def kept_form(test: str, count: int, seed: int, rate: float = 1e-4, bandwidth: float = 0.5, budget: int = 1,
              arm: str | None = None) -> dict:
    """The method (Amendment 2): per-neuron thresholds in the layer's cut-off, all from 1, rate 0.005, the one-sided
    multiplier, the correction at ``rate``, the kernel's width ``bandwidth``."""
    c = joint(test, k_for(test, count), seed, 0.005, rate, arm="joint-cut")
    c["trainable"]["mask"].update({"units": "layer_cut", "bandwidth": float(bandwidth)})
    c["log"]["probe"]["reference"] = None
    name = arm or f"joint-cut-bw{bandwidth:g}-thr0.005-fresh-b{budget}" + ("" if rate == 1e-4 else f"-corr{rate:g}")
    return named(_placed(c, budget), name)


def cutoff_baseline(test: str, count: int, seed: int, rate: float = 1e-4, budget: int = 1) -> dict:
    """The variable-count baseline (Amendment 2, B): an untrained magnitude cut-off per layer, calibrated so the
    layer keeps K / layers on average, with the trained correction at ``rate``. It is the kept form with the
    thresholds left at 1 and no multiplier; round 6's ``joint-cut-frozen`` run is this arm at 64 a layer, 1e-4,
    seed 42."""
    c = kept_form(test, count, seed, rate, bandwidth=0.2, budget=budget, arm="x")
    c["trainable"].update({"train": "correction", "correction_lr": None})
    c["trainable"]["mask"]["average_from_step"] = None
    c["optim"]["lr"] = rate
    c["objective"]["terms"] = []
    return named(c, curve_arm("cutoff-rcorr", budget, rate))


def cutoff06_configs(test: str = "il06") -> list[dict]:
    """Qwen3-0.6B: the cut-off baseline on the three-rate grid at 64 and 128 a layer (seed 42; 64 at 1e-4 is round
    6's run), on seeds 0 and 1 at 1e-4, and at 32 and 256 on seed 42."""
    out = [cutoff_baseline(test, count, SEED, rate) for count in (MAIN, 128) for rate in GRID if (count, rate) != (MAIN, 1e-4)]
    out += [cutoff_baseline(test, count, seed) for count in (MAIN, 128) for seed in neurons.SEEDS[1:]]
    out += [cutoff_baseline(test, count, SEED) for count in (32, 256)]
    return out


GRID17 = (1e-5,) + GRID      # Qwen3-1.7B: top-k's grid was extended down by one value, so every arm gets the four


def cutoff17_configs(test: str = "il17") -> list[dict]:
    """Qwen3-1.7B: the cut-off baseline on the same four rates as top-k at 64 and 128 a layer, seed 42."""
    return [cutoff_baseline(test, count, SEED, rate) for count in (MAIN, 128) for rate in GRID17]


FROZEN_WIDTH: float | None = 0.5      # the kernel's width of the frozen form, from round 6's validation numbers (0.2 is equivalent: log)


def _width() -> float:
    if FROZEN_WIDTH is None:
        raise RuntimeError("the frozen form's kernel width is not set yet (round 6 decides it on validation)")
    return FROZEN_WIDTH


def no_correction(test: str, count: int, seed: int = SEED) -> dict:
    """Amendment 2, E: the frozen form with no trained correction (thresholds in the layer's cut-off, from 1, rate
    0.005, the multiplier; dropped neurons at their mean and nothing else trained)."""
    c = mask(test, k_for(test, count), seed, 0.005, arm="mask-cut")
    c["trainable"]["mask"].update({"units": "layer_cut", "bandwidth": float(_width())})
    return named(_placed(c), f"mask-cut-bw{_width():g}-thr0.005-fresh-b1")


def reference_configs_e(test: str = "il06") -> list[dict]:
    """E's three arms at 64 and 128 a layer, seed 42: the frozen form without the correction; the earlier mask alone
    (thresholds in each neuron's own scale at 0.1, as part B chose) on the same fresh contexts; top-k alone (nothing
    trained, scored only)."""
    out = []
    for count in (MAIN, 128):
        k = k_for(test, count)
        out.append(no_correction(test, count))
        out.append(named(_placed(mask(test, k, SEED, 0.1)), "mask-thr0.1-fresh-b1"))
        alone = probed(neurons.config("topk-uniform", SETTINGS[test], k, SEED), test, "topk-alone")
        alone["data"].update({"token_file": FRESH_FILE, "token_sha256": FRESH_SHA256})     # the same rows 0 to 43,000
        out.append(alone)
    return out


def frozen17_configs(test: str = "il17") -> list[dict]:
    """Amendment 2, D, first step: the frozen form on Qwen3-1.7B at 64 and 128 a layer on the four rates of the
    correction that both baselines were given there, seed 42."""
    return [kept_form(test, count, SEED, rate, bandwidth=_width(), arm=None if rate == 1e-4 else f"joint-cut-bw{_width():g}-thr0.005-fresh-b1-corr{rate:g}")
            for count in (MAIN, 128) for rate in GRID17]


RATE17 = {32: 1e-4, 64: 1e-4, 128: 3e-5, 256: 3e-5}    # top-k's rate on Qwen3-1.7B by count (64 and 128 chosen on validation; 32 and 256 take their neighbour's)


def topk17_rest(test: str = "il17") -> list[dict]:
    """Top-k with the correction on Qwen3-1.7B at its chosen rates: seed 1 at 64 and 128 (seed 0 is the data-order-0
    run), seed 42 at 32 and 256."""
    out = [named(fresh(baseline(test, k_for(test, count), 1, RATE17[count])), curve_arm("topk-rcorr", 1, RATE17[count])) for count in (MAIN, 128)]
    out += [named(fresh(baseline(test, k_for(test, count), SEED, RATE17[count])), curve_arm("topk-rcorr", 1, RATE17[count])) for count in (32, 256)]
    return out


TRACK = 0.05     # share of the way the tracked cut-off moves to the batch's own cut-off at each step


def tracked_cutoff(test: str, count: int, seed: int, rate: float = 1e-4, budget: int = 1) -> dict:
    """The cut-off baseline with its cut-off kept calibrated: as built first, the untrained cut-off drifted to 1.1 to
    1.8 times the count it was calibrated for while the correction trained, so it was scored far from where it
    trained. Here each layer's cut-off follows the batch (``track_cut``); nothing about the selection is trained."""
    c = cutoff_baseline(test, count, seed, rate, budget=budget)
    c["trainable"]["mask"]["track_cut"] = TRACK
    return named(c, curve_arm("cutoff-track-rcorr", budget, rate))


def tracked06_configs(test: str = "il06") -> list[dict]:
    out = [tracked_cutoff(test, count, SEED, rate) for count in (MAIN, 128) for rate in GRID]
    out += [tracked_cutoff(test, count, seed) for count in (MAIN, 128) for seed in neurons.SEEDS[1:]]
    out += [tracked_cutoff(test, count, SEED) for count in (32, 256)]
    return out


def tracked17_configs(test: str = "il17") -> list[dict]:
    return [tracked_cutoff(test, count, SEED, rate) for count in (MAIN, 128) for rate in GRID17]


FROZEN_RATE17 = 3e-5     # the frozen form's best rate of the correction on Qwen3-1.7B at 64 and at 128 (validation, seed 42)


def frozen17_rest(test: str = "il17") -> list[dict]:
    """The frozen form on Qwen3-1.7B at its best rate: seeds 0 and 1 at 64 and 128, seed 42 at 32 and 256."""
    arm = f"joint-cut-bw{_width():g}-thr0.005-fresh-b1-corr{FROZEN_RATE17:g}"
    out = [kept_form(test, count, seed, FROZEN_RATE17, bandwidth=_width(), arm=arm) for count in (MAIN, 128) for seed in neurons.SEEDS[1:]]
    out += [kept_form(test, count, SEED, FROZEN_RATE17, bandwidth=_width(), arm=arm) for count in (32, 256)]
    return out


def tracked17_rest(test: str = "il17") -> list[dict]:
    """The tracked cut-off baseline on Qwen3-1.7B at its rates chosen on validation (1e-4 at 64, 3e-5 at 128, as
    top-k's; 32 and 256 take their neighbour's): seeds 0 and 1 at 64 and 128, seed 42 at 32 and 256."""
    out = [tracked_cutoff(test, count, seed, RATE17[count]) for count in (MAIN, 128) for seed in neurons.SEEDS[1:]]
    out += [tracked_cutoff(test, count, SEED, RATE17[count]) for count in (32, 256)]
    return out


# ----------------------------------------------------------------------------------- Amendment 2, F: the long runs and the ablation


LONG = {"il06": 4, "il17": 8}      # times the model's budget: 160,000 contexts on both


def long_configs(test: str) -> list[dict]:
    """The frozen form at 160,000 contexts at 128 a layer, seed 42, with top-k with the correction at the same tokens
    (a verdict needs matched tokens); on Qwen3-0.6B the tracked cut-off baseline too (on Qwen3-1.7B it would take
    about 14 hours and is left out)."""
    budget = LONG[test]
    rate = 1e-4 if test == "il06" else RATE17[128]
    form_rate = 1e-4 if test == "il06" else FROZEN_RATE17
    arm = f"joint-cut-bw{_width():g}-thr0.005-fresh-b{budget}" + ("" if form_rate == 1e-4 else f"-corr{form_rate:g}")
    out = [kept_form(test, 128, SEED, form_rate, bandwidth=_width(), budget=budget, arm=arm),
           named(_placed(baseline(test, k_for(test, 128), SEED, rate), budget), curve_arm("topk-rcorr", budget, rate))]
    if test == "il06":
        out.append(tracked_cutoff(test, 128, SEED, rate, budget=budget))
    return out


def ablation17_configs(test: str = "il17") -> list[dict]:
    """Remove-one on Qwen3-1.7B at 64 and 128 a layer, seed 42 (the thresholds' training is the tracked cut-off
    baseline): the cut-off units removed (the old joint arm: thresholds in each neuron's own scale at 0.1, the
    correction at the frozen form's rate), and the correction removed."""
    out = []
    for count in (MAIN, 128):
        old = joint(test, k_for(test, count), SEED, neurons.LR, FROZEN_RATE17)
        old["log"]["probe"]["reference"] = None
        out.append(named(_placed(old), curve_arm("joint", 1, FROZEN_RATE17)))
        out.append(no_correction(test, count))
    return out


def tracked06_seeds_128(test: str = "il06") -> list[dict]:
    """The tracked cut-off at 128 a layer on Qwen3-0.6B at 3e-5, the rate its grid picked on validation (by 0.5%
    over 1e-4), on seeds 0 and 1."""
    return [tracked_cutoff(test, 128, seed, 3e-5) for seed in neurons.SEEDS[1:]]


# ----------------------------------------------------------------------------------- the co-author's cluster: Qwen3-8B and Qwen3-14B


CLUSTER_RATE = 3e-5      # the correction's rate for every arm: no grid fits in one day; 3e-5 was best or tied on Qwen3-1.7B


def cluster_configs(test: str, contexts: int, seeds=(SEED,), check: bool = False, counts=(MAIN, 128),
                    rate: float = CLUSTER_RATE) -> list[dict]:
    """The main result on a large model, in order of priority: at 64 then 128 a layer, the method, top-k with the
    correction and the cut-off baseline kept calibrated, every arm at ``rate`` (3e-5 unless given), reading
    ``contexts`` fresh contexts."""
    out = []
    for seed in seeds:
        for count in counts:
            runs = [kept_form(test, count, seed, rate, bandwidth=0.5, arm=f"joint-cut-bw0.5-thr0.005-fresh-b1-corr{rate:g}"),
                    named(fresh(baseline(test, k_for(test, count), seed, rate)), curve_arm("topk-rcorr", 1, rate)),
                    tracked_cutoff(test, count, seed, rate)]
            for c in runs:
                c["optim"]["train_contexts"] = contexts
                n = contexts // (c["data"]["batch_contexts"] * c["optim"]["accumulate"])
                if c["trainable"]["mask"].get("average_from_step") is not None:
                    c["trainable"]["mask"]["average_from_step"] = n - round(neurons.AVERAGE_SHARE * n)
                c["log"]["snapshot_at"] = []          # a snapshot of the correction is 5 to 8 GB on these models
                if check:                              # a few minutes: two deep probe points, a small scoring pass
                    c["log"]["probe"]["deep_points"] = 2
                    c["log"]["probe"]["final_rows"] = [c["log"]["probe"]["final_rows"][0], c["log"]["probe"]["final_rows"][0] + 16]
                    c["eval"]["contexts"] = 16
                    c["eval"]["matched"]["contexts"] = 16
                    c["trainable"]["calibration_batches"] = 4
                out.append(c)
    return out


# ----------------------------------------------------------------------------------- 32 and 256 a layer on three seeds


def edge_seeds(test: str) -> list[dict]:
    """Seeds 0 and 1 at 32 and 256 a layer for the three arms (Qwen3-0.6B's top-k has them already), each arm at the
    rate it uses at that count, so "not worse on average at 32 and 256" rests on three seeds."""
    out = []
    for count in (32, 256):
        for seed in neurons.SEEDS[1:]:
            if test == "il06":
                out += [kept_form(test, count, seed, bandwidth=_width()), tracked_cutoff(test, count, seed)]
            else:
                rate = RATE17[count]
                arm = f"joint-cut-bw{_width():g}-thr0.005-fresh-b1-corr{FROZEN_RATE17:g}"
                out += [named(fresh(baseline(test, k_for(test, count), seed, rate)), curve_arm("topk-rcorr", 1, rate)),
                        kept_form(test, count, seed, FROZEN_RATE17, bandwidth=_width(), arm=arm), tracked_cutoff(test, count, seed, rate)]
    return out


# ----------------------------------------------------------------------------------- the main runs again, with their checkpoints kept


KEPT = {("il06", "topk", 64, 42), ("il06", "topk", 128, 42), ("il06", "cutoff", 64, 42)}     # checkpoints already on the laptop


def again_with_checkpoints(test: str) -> list[dict]:
    """The three arms at 64 and 128 a layer on three seeds, exactly as reported, run again so that their trained
    weights are kept (the first runs were collected without them). Named with ``-ck``; each is compared with its
    first run. Nothing in these arms draws random numbers, so only the GPU differs."""
    out = []
    for count in (MAIN, 128):
        for seed in neurons.SEEDS:
            if test == "il06":
                arms = {"topk": named(fresh(at_level(baseline(test, k_for(test, count), seed, 1e-4), 1)), curve_arm("topk-rcorr", 1, 1e-4)),
                        "cutoff": tracked_cutoff(test, count, seed, 3e-5 if count == 128 else 1e-4),
                        "form": kept_form(test, count, seed, bandwidth=_width())}
            else:
                rate = RATE17[count]
                arms = {"topk": named(fresh(baseline(test, k_for(test, count), seed, rate)), curve_arm("topk-rcorr", 1, rate)),
                        "cutoff": tracked_cutoff(test, count, seed, rate),
                        "form": kept_form(test, count, seed, FROZEN_RATE17, bandwidth=_width(),
                                          arm=f"joint-cut-bw{_width():g}-thr0.005-fresh-b1-corr{FROZEN_RATE17:g}")}
            out += [named(c, c["run"]["arm"] + "-ck") for key, c in arms.items() if (test, key, count, seed) not in KEPT]
    return out


# ----------------------------------------------------------------------------------- Qwen2.5-0.5B, for MIB's circuit tasks


def mib_model_configs(test: str = "il05") -> list[dict]:
    """The three arms on Qwen2.5-0.5B (the Qwen model MIB scores), as on Qwen3-0.6B: 40,000 fresh contexts, 8 an
    update, every arm's correction at 1e-4 (not tuned on this model). 64 a layer on three seeds, 128 on seed 42.
    Their masks are then read as rankings of the MLP neurons on MIB's tasks (``lsae.experiments.circuits``)."""
    out = []
    for count, seeds in ((MAIN, neurons.SEEDS), (128, neurons.SEEDS[:1])):
        for seed in seeds:
            out += [named(_placed(baseline(test, k_for(test, count), seed, 1e-4)), curve_arm("topk-rcorr", 1, 1e-4)),
                    tracked_cutoff(test, count, seed), kept_form(test, count, seed, bandwidth=_width())]
    return out


def probing_512(test: str = "il17") -> list[dict]:
    """The three arms at 512 a layer on Qwen3-1.7B (8.33% of a layer), seeds 0 and 1, each at 3e-5 (256's rate, not
    tuned here), trained only to be probed: does the method's probing improve with the count?"""
    count, rate = 512, RATE17[256]
    arm = f"joint-cut-bw{_width():g}-thr0.005-fresh-b1-corr{FROZEN_RATE17:g}"
    out = []
    for seed in neurons.SEEDS[1:]:
        out += [named(fresh(baseline(test, k_for(test, count), seed, rate)), curve_arm("topk-rcorr", 1, rate)),
                tracked_cutoff(test, count, seed, rate), kept_form(test, count, seed, FROZEN_RATE17, bandwidth=_width(), arm=arm)]
    return out


# ----------------------------------------------------------------------------------- fixed-KL task (3 Dec), step 4: top-k as published


PUBLISHED_FORMS = {"recon": "recon", "reconskip": "recon_skip"}


def published_topk(test: str, count: int, seed: int, form: str, budget: int = 1) -> dict:
    """Top-k + trained correction as Shabalin and Piotrowski describe it (arXiv 2610.24521, appendix A.1), on our
    text, contexts and contexts an update: top-k by |activation| per token and layer, dropped neurons at zero; the
    correction ``recon`` (y R + b) or ``reconskip`` (y R + x S + b), R from the identity; per-layer FVU plus the KL
    matched to it in size at every step; Muon for the matrices and Adam for the biases at 1e-4, 200 warm-up steps
    and no decay. Everything else is our tuned top-k baseline's."""
    c = _placed(baseline(test, k_for(test, count), seed, 1e-4), budget)
    c["trainable"].update({"off_value": "zero", "correction": PUBLISHED_FORMS[form], "loss": "fvu_plus_matched_kl"})
    c["trainable"]["mask"]["score"] = "absolute"
    c["optim"].update({"lr": 1e-4, "warmup_steps": 200, "schedule": "cosine", "min_lr_factor": 1.0, "matrix_optimizer": "muon"})
    return named(c, f"topk-pub-{form}-fresh-b{budget}")


def published_configs() -> list[dict]:
    """Step 4: both forms at 64 and 128 a layer, seed 42, on both models; the bypass form at 160,000 contexts at 64
    a layer on Qwen3-0.6B."""
    out = [published_topk(test, count, SEED, form) for test in ("il06", "il17") for count in (MAIN, 128) for form in PUBLISHED_FORMS]
    out.append(published_topk("il06", MAIN, SEED, "reconskip", budget=LONG["il06"]))
    return out


def published_check() -> list[dict]:
    """The full-size check of step 4: 100 steps of the published recipe (the bypass form, which holds the most) on
    each model at 128 a layer, with the probe on, scored on a few contexts."""
    return [named(shortened(published_topk(test, 128, SEED, "reconskip")), "topk-pub-reconskip-fresh-b1-check") for test in ("il06", "il17")]


# ----------------------------------------------------------------------------------- fixed-KL task (3 Dec), step 6: the constraint turned round


PILOT_CONTROLLERS = {
    # attempt -> the multiplier on the count. A linear price per kept neuron (the frozen form's settles near 0.1 / 1792,
    # about 5e-5 a neuron), raised while the running average of the batch KL is under the target and lowered while it
    # is over, never below zero: coef <- max(0, coef + step * (target - average KL)).
    1: {"step_size": 1.25e-5, "ema_momentum": 0.95, "initial": 5e-5},
    # attempt 1 (log): the KL starts far above the target, the price sits at 0 for 600 steps and the count balloons to
    # 3 times its start before the price brings it down. Attempt 2 keeps attempt 1's price and adds the frozen form's
    # own one-sided multiplier as a ceiling at the starting count, so the count can only fall from its start.
    2: {"step_size": 1.25e-5, "ema_momentum": 0.95, "initial": 5e-5, "ceiling": True},
}


def fixed_kl_pilot(target: float, attempt: int = 1, test: str = "il06", count: int = MAIN, seed: int = SEED) -> dict:
    """The frozen form with the constraint turned round: minimise the count subject to KL at or under ``target``. The
    thresholds start where the frozen form's do (the layer's cut-off for ``count`` a layer) and everything else is
    the frozen form; only the objective term changes. Scored at the gate it trains with (no scale solved for a
    count): validation KL and count on the validation rows, test KL and count on the test rows."""
    if test == "il17":     # the frozen form on Qwen3-1.7B: the correction at its own rate
        c = kept_form(test, count, seed, FROZEN_RATE17, bandwidth=_width(), arm=f"joint-cut-bw{_width():g}-thr0.005-fresh-b1-corr{FROZEN_RATE17:g}")
    else:
        c = kept_form(test, count, seed, bandwidth=_width())
    ctl = PILOT_CONTROLLERS[attempt]
    ceiling = c["objective"]["terms"] if ctl.get("ceiling") else []     # the frozen form's term: count at most its start
    c["objective"]["terms"] = ceiling + [{"count": "active", "target": float(target), "sense": "lower", "driven_by": "kl",
                                "penalty": {"kind": "linear"},
                                "controller": {"kind": "dual_ascent", "step_size": ctl["step_size"], "cap": None,
                                               "ema_momentum": ctl["ema_momentum"], "initial": ctl["initial"]}}]
    c = named(c, f"fixedkl-pilot-a{attempt}-t{target:.4f}")      # named by the count its thresholds start from
    c["eval"]["matched"] = None
    return c


PILOT_TARGET = 0.4277     # the comparator's validation KL at 64 a layer on Qwen3-0.6B: the published bypass form, seed 42 (step 4)


def pilot_configs(attempt: int) -> list[dict]:
    """One attempt at the controller, with its 100-step full-size check."""
    run = fixed_kl_pilot(PILOT_TARGET, attempt)
    check = copy.deepcopy(run)
    check["eval"]["matched"] = {"target_l0": float(MAIN * 28)}     # only for the name shortened() gives
    check = shortened(check)
    check["eval"]["matched"] = None
    return [check, run]


PILOT_TARGETS = {("il06", MAIN): 0.4277, ("il06", 128): 0.3339,   # the comparator's validation KL at each count (step 4)
                 ("il17", MAIN): 0.5480, ("il17", 128): 0.4049}


def pilot_followup(test: str = "il06") -> list[dict]:
    """Attempt 1 passed (log): the 128 target with its 100-step check, and seeds 0 and 1 at both targets, each run
    starting its thresholds from the comparator's own count."""
    out = []
    check = copy.deepcopy(fixed_kl_pilot(PILOT_TARGETS[test, 128], 1, test, 128, SEED))
    check["eval"]["matched"] = {"target_l0": float(128 * 28)}
    check = shortened(check)
    check["eval"]["matched"] = None
    out.append(check)
    out.append(fixed_kl_pilot(PILOT_TARGETS[test, 128], 1, test, 128, SEED))
    for count in (MAIN, 128):
        for seed in neurons.SEEDS[1:]:
            out.append(fixed_kl_pilot(PILOT_TARGETS[test, count], 1, test, count, seed))
    return out


def pilot17() -> list[dict]:
    """Step 6 on Qwen3-1.7B: attempt 1's controller at both targets, seed 42, with a 100-step check first."""
    run64 = fixed_kl_pilot(PILOT_TARGETS["il17", MAIN], 1, "il17", MAIN, SEED)
    check = copy.deepcopy(run64)
    check["eval"]["matched"] = {"target_l0": float(MAIN * 28)}
    check = shortened(check)
    check["eval"]["matched"] = None
    return [check, run64, fixed_kl_pilot(PILOT_TARGETS["il17", 128], 1, "il17", 128, SEED)]


def fixedkl_extra() -> list[dict]:
    """The open items after the first close (4 Dec): the method with the correction at 1e-4 on Qwen3-1.7B at 64 a layer,
    seeds 0 and 1, to be probed; step 6 on Qwen3-1.7B, seeds 0 and 1 at both targets."""
    out = [kept_form("il17", MAIN, seed, 1e-4, bandwidth=_width()) for seed in neurons.SEEDS[1:]]
    out += [fixed_kl_pilot(PILOT_TARGETS["il17", count], 1, "il17", count, seed) for count in (MAIN, 128) for seed in neurons.SEEDS[1:]]
    return out


PUBLISHED_BEST = {("il06", MAIN): "reconskip", ("il06", 128): "reconskip", ("il17", MAIN): "recon", ("il17", 128): "recon"}


def published_seeds() -> list[dict]:
    """Seeds 0 and 1 of the published recipe at each model and count, in the form with the lower validation KL on seed 42
    (step 4), so that its comparison with tuned top-k has three seeds."""
    return [published_topk(test, count, seed, PUBLISHED_BEST[test, count]) for (test, count) in PUBLISHED_BEST for seed in neurons.SEEDS[1:]]


# ----------------------------------------------------------------------------------- the count control on Qwen3-8B (7 Dec)


def tracked_form(test: str, count: int, seed: int, rate: float = 1e-4, budget: int = 1) -> dict:
    """The method with its cut-offs kept calibrated (repair of 7 Dec): the kept form with one thing changed, each
    layer's cut-off following the batch as the tracked baseline's does. On Qwen3-8B the count triples within 50
    updates while the thresholds are still at 1, because the correction's first updates enlarge the activations; the
    multiplier then drives the thresholds to 2.5 times the cut-off and the run ends under its budget."""
    c = kept_form(test, count, seed, rate, bandwidth=0.5, budget=budget, arm="x")
    c["trainable"]["mask"]["track_cut"] = TRACK
    return named(c, f"joint-cut-track-bw0.5-thr0.005-fresh-b{budget}" + ("" if rate == 1e-4 else f"-corr{rate:g}"))


def repair_small() -> list[dict]:
    """The tracked form where the method already works: 64 a layer on Qwen3-0.6B and Qwen3-1.7B, seed 42, each at the
    method's own rate of the correction. A full-size check of the path, and whether tracking costs anything there."""
    return [tracked_form("il06", MAIN, SEED), tracked_form("il17", MAIN, SEED, FROZEN_RATE17)]


def repair_cluster(counts=(MAIN, 128), contexts: int = 20000) -> list[dict]:
    """The tracked form on Qwen3-8B at the cluster runs' settings (20,000 contexts, the correction at 3e-5, seed 42),
    to be read against the cluster's three arms on the same seed."""
    out = []
    for count in counts:
        c = tracked_form("il8", count, SEED, CLUSTER_RATE)
        c["optim"]["train_contexts"] = contexts
        n = contexts // (c["data"]["batch_contexts"] * c["optim"]["accumulate"])
        if c["trainable"]["mask"].get("average_from_step") is not None:
            c["trainable"]["mask"]["average_from_step"] = n - round(neurons.AVERAGE_SHARE * n)
        c["log"]["snapshot_at"] = []          # as the cluster runs: a snapshot of the correction is 5 to 8 GB
        out.append(c)
    return out


# ----------------------------------------------------------------------------------- Qwen3-8B and Qwen3-14B with the tracked form (8 Dec)

# The correction's rate on a large model, every arm. Qwen3-8B: the cluster's 3e-5. Qwen3-14B: at 3e-5 the method's
# first run left 0.9 nats for 5.5 at step 600 and stayed there for 200 updates (9 Dec); 2e-5 is the rate the plan
# named beforehand for that case, the one that keeps rate x width where the tuned rate has it on Qwen3-0.6B
# (1e-4 x 1,024 = 2e-5 x 5,120 = 0.10; Qwen3-8B at 3e-5 is 0.12, Qwen3-14B at 3e-5 is 0.15).
LARGE_RATE = {"il8": CLUSTER_RATE, "il14": 2e-5}
# The largest norm an update's gradient may have, every arm, in the stable recipe (9 Dec). On every model about one
# update in a thousand has a gradient 20 to 200 times the median's norm; Adam, unclipped, turns one such gradient
# into a coherent step of about 3 times the rate on every entry it touches for ten updates. Nothing follows on
# Qwen3-0.6B and 1.7B (largest 24 to 29 times the median); on Qwen3-8B excursions of several nats in two top-k runs
# and one collapse of the method follow gradient norms of 331 to 1,803 (median 4 to 9); on Qwen3-14B the method's
# run left 0.7 nats for 5.6 at step 840 at 2e-5 (gradient norm 631 against a median of 4.9) as it had at step 600 at
# 3e-5 (341), and the cut-off's had 1,483 at step 857. 10 is about twice the median of an update on both models and
# above 97% of Qwen3-14B's updates (steps 100 to 800 at 2e-5: median 4.9, 95% under 7.4).
LARGE_CLIP = 10.0
# "first": the cluster's settings with the method's cut-off tracked (Qwen3-8B's runs of 5 to 8 Dec). "stable": also
# the clip, the frozen model in half precision (the precision its weights are released in), and the three settings
# that keep a run inside an 80 GB card and change nothing trained (Adam's fused step, the lean probe, the sliced
# gradients). Qwen3-14B runs only in the stable recipe.
RECIPE = {"il8": "first", "il14": "stable"}


def large_configs(test: str, contexts: int, seeds=(SEED,), counts=(MAIN, 128), check: bool = False, rate: float | None = None,
                  recipe: str | None = None) -> list[dict]:
    """The three arms on a large model, the method with its cut-off following the batch (the form that holds the
    count on Qwen3-8B): ``cluster_configs`` with that one change to the method's runs, and in the stable recipe
    (``RECIPE``) every arm with its update's gradient norm clipped at ``LARGE_CLIP``, the frozen model in half
    precision, Adam's fused step, the lean probe and the sliced gradients. The method's averaged thresholds are not
    kept there (their scoring is a second solve and a second pass over the test rows that no table reads)."""
    recipe = recipe or RECIPE[test]
    if recipe not in ("first", "stable") or (test == "il14" and recipe != "stable"):
        raise ValueError(f"no recipe {recipe!r} for {test}")
    out = []
    for c in cluster_configs(test, contexts, seeds, check, counts, rate=LARGE_RATE[test] if rate is None else rate):
        if c["run"]["arm"].startswith("joint-cut-bw"):
            c["trainable"]["mask"]["track_cut"] = TRACK
            c = named(c, c["run"]["arm"].replace("joint-cut-bw", "joint-cut-track-bw"))
        if recipe == "stable":
            c["optim"]["max_grad_norm"] = LARGE_CLIP
            c = named(c, f"{c['run']['arm']}-clip{LARGE_CLIP:g}")
            c["model"]["dtype"] = "bfloat16"
            c["optim"]["fused"] = True
            c["log"]["probe"]["lean"] = True
            c["trainable"]["slice_gradients"] = True
            if c["trainable"]["mask"].get("average_from_step") is not None:
                c["trainable"]["mask"]["average_from_step"] = None
        out.append(c)
    return out

