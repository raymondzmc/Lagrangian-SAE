"""Every arm that has run under the neuron plans, as one table (lead author, 25 Nov): the grouping of arms, what a
row says about an arm (its trained parameters, steps, rate) and the flags of a cell. ``scripts/tables.py neuron-all``
prints the table from ``runs/``; nothing here holds a result.

A row is an arm as its runs name it, with the doubled-length runs of a cell (tests ``ngl``, ``nql``, ``nq15l``) as a
row of their own. T3's own runs (tests ``t3``, ``t3q``; scored as they ran, not at a matched count) are shown only for
arms that were never run again under the later plans.
"""

import re
import statistics

from lsae.experiments import neurons

MODEL_OF = {"ng": "gpt2", "ngl": "gpt2", "t3": "gpt2", "nq": "qwen", "nql": "qwen", "t3q": "qwen", "nq15": "qwen15", "nq15l": "qwen15"}
MODEL_NAMES = {"gpt2": "GPT-2 small", "qwen": "Qwen2.5-0.5B", "qwen15": "Qwen2.5-1.5B"}
D_MODEL = {"gpt2": 768, "qwen": 896, "qwen15": 1536}   # residual width: the side of a correction's matrices
DOUBLED, T3 = set(neurons.LONG.values()), {"t3", "t3q"}


def columns() -> list[tuple[str, float, int]]:
    """(model, share, K): GPT-2 small and Qwen2.5-0.5B at the five shares, Qwen2.5-1.5B at its two."""
    out = []
    for model in ("gpt2", "qwen", "qwen15"):
        setting = neurons.MODELS[model]
        total = setting.n_layers * setting.n_neurons
        ks = neurons.budgets(setting) if model != "qwen15" else list(setting.budgets)
        out += [(model, round(k / total, 2), k) for k in ks]
    return out


# ------------------------------------------------------------------------------------------- groups

GROUPS = ("Nothing trained", "Only the selection trained", "Offset and scalar add-on", "Weights added: re-mixing only",
          "Weights added: bypass only", "Weights added: trained correction",
          "Weights added: mask, then trained correction", "Weights added: mask + trained correction, joint", "Circuit check")

# the eight untrained masks that compete for "the best untrained arm", in the plan's order, by name
UNTRAINED_NAMES = {
    "topk-uniform": "uniform top-k: the K / layers largest magnitudes in every layer, per token",
    "topk-pooled": "pooled top-k: the K largest per token over all layers, magnitudes divided by each neuron's scale",
    "topk-contrib": "uniform top-k by contribution: magnitude times the norm of the neuron's output weights",
    "topk-pooled-contrib": "pooled top-k by contribution",
    "M-pct": "percentile thresholds, one a neuron, as calibrated (the learned mask's starting point)",
    "L-pct": "percentile thresholds, one a layer, as calibrated",
    "topk-realloc": "top-k a layer with each layer's k taken from the learned mask",
    "topk-greedy": "greedy allocation: top-k a layer, the split across layers chosen by KL on calibration batches",
}
OTHER_NAMES = {
    "attribution": "reference: pooled top-k by attribution (needs a backward pass per token)",
    "topk-random": "reference: K / layers neurons a layer at random",
    "topk-inverse": "reference: the K / layers smallest magnitudes a layer",
    "topk-uniform-zero": "uniform top-k with dropped neurons at zero, not at their mean",
    "M-dual": "learned thresholds, one a neuron, the count held at K by a multiplier (rate 0.1)",
    "M-dual-lr0.01": "learned thresholds at rate 0.01 (the two-rate procedure's second rate)",
    "M-layer": "ablation: one learned threshold a layer",
    "M-dual-perlayer": "ablation: one multiplier a layer, each layer held at K / layers",
    "M-dual-zero": "ablation: learned thresholds with dropped neurons at zero",
    "M-dual-check": "check: the learned arm trained again under the later plan's code",
    "HC-static": "hard-concrete gates, one a neuron (the published static-mask recipe), at its chosen rate",
    "M-dual-fixcons": "tried fix: Adam's step scaled by the gradient's consistency",
    "M-dual-fixkern": "tried fix: a kernel width per neuron holding 0.2 of its tokens",
    "M-dual-frozen": "diagnosis: the multiplier frozen",
    "M-dual-acc4": "diagnosis: four times the batch",
    "M-dual-b0.99": "diagnosis: Adam's first moment at 0.99",
    "M-dual-short": "diagnosis: stopped early",
    "M-dual-stay": "diagnosis: the rate-0.01 mask, 1,000 steps at a constant 0.1",
    "M-dual-leave": "diagnosis: the rate-0.1 run's worst snapshot, 1,000 steps at a constant 0.01",
    "M-dual-inst": "the learned arm with each threshold's path recorded",
    "M-dual-snap": "the learned arm with snapshots kept",
    "M-dual-lr0.01-long": "learned thresholds at rate 0.01, twice the steps",
    "topk-uniform+scale": "uniform top-k with a trained offset and one scalar a layer",
    "M-dual+scale-joint": "learned thresholds trained jointly with an offset and one scalar a layer",
    "topk-uniform+remix": "uniform top-k with the re-mixing matrix and offset (no bypass)",
    "topk-uniform+rcorr": "uniform top-k with the trained correction, rate 1e-4",
    "topk-uniform+rcorr-tuned": "uniform top-k with the trained correction, at the rate its pilots chose",
    "M-dual+rcorr": "the learned mask (rate 0.1), then the trained correction on it",
    "M-dual+rcorr-joint": "learned thresholds (rate 0.1) and the trained correction, trained together",
    "M-dual+rcorr-joint-t0.01": "learned thresholds (rate 0.01) and the trained correction, trained together",
    "M-dual-bw0.05": "diagnosis: kernel width 0.05 in place of 0.2",
    "M-dual-bw0.4": "diagnosis: kernel width 0.4 in place of 0.2",
    "M-dual-snapcheck": "a 40-step check of the snapshot code",
    "M-dual-perlayer-snap": "one multiplier a layer, with snapshots kept",
    "M-timing-b4": "timing run, 4 contexts a step",
    "M-timing-b8": "timing run, 8 contexts a step (did not fit the card)",
    "topk-uniform+rcorr-curve": "the trained correction at 1e-4 again, with its validation curve kept",
    "topk-greedy-m5": "greedy allocation, pilot: 5% of the budget moved a step",
    "topk-greedy-m10": "greedy allocation, pilot: 10% of the budget moved a step",
}
_PATTERNS = (
    (re.compile(r"M-dual-c200-lr([0-9.]+)"), "diagnosis: the rate-0.01 mask, 200 steps at a constant {0}"),
    (re.compile(r"M-fixed-x([0-9.]+)"), "learned thresholds with a constant coefficient on the count, {0} times the one the multiplier implies"),
    (re.compile(r"M-fixed-interp"), "learned thresholds with a constant coefficient, the one interpolated from the fixed-coefficient runs to land on K"),
    (re.compile(r"M-pilot-eta([0-9.]+)-lr([0-9.]+)"), "T3's pilot (short run): multiplier step {0}, rate {1}"),
)


def group_of(arm: str) -> int:
    """The index in ``GROUPS`` of an arm of the KL plans, from its name."""
    if "+scale" in arm:
        return 2
    if "+remix" in arm:
        return 3
    if "+corr" in arm:
        return 4
    if arm.startswith("M-dual+rcorr-joint"):
        return 7
    if arm.startswith("M-dual+rcorr"):
        return 6
    if "+rcorr" in arm:
        return 5
    if arm.startswith(("M-dual", "M-fixed", "M-pilot", "M-layer", "M-timing", "HC-")):
        return 1
    return 0


_ORDER = [*UNTRAINED_NAMES, *OTHER_NAMES]


def row_order(key: tuple[str, str]) -> tuple:
    arm, variant = key
    base = arm if arm in _ORDER else next((a for a in sorted(_ORDER, key=len, reverse=True) if arm.startswith(a)), arm)
    return (group_of(arm), _ORDER.index(base) if base in _ORDER else len(_ORDER), base, arm != base, arm, variant)


_PILOT = re.compile(r"-lr([0-9.e-]+)$")


def name_of(arm: str) -> str:
    """What the arm is, in words: its own entry, or its base arm's with what the suffix changes."""
    if arm in UNTRAINED_NAMES:
        return UNTRAINED_NAMES[arm]
    if arm in OTHER_NAMES:
        return OTHER_NAMES[arm]
    for pattern, words in _PATTERNS:
        match = pattern.fullmatch(arm)
        if match:
            return words.format(*match.groups())
    pilot = _PILOT.search(arm)
    if pilot and arm[:pilot.start()] in {**UNTRAINED_NAMES, **OTHER_NAMES, "topk-uniform+corr": ""}:
        base = arm[:pilot.start()]
        words = {"topk-uniform+corr": "uniform top-k with the bypass and offset only"}.get(base) or name_of(base).split(", rate")[0].split(" (rate")[0]
        return f"{words}; pilot at rate {pilot[1]}"
    return ""


# ------------------------------------------------------------------------------------------- a run


def run_key(name: str) -> tuple[str, str, int, int] | None:
    match = neurons._NAME.fullmatch(name)
    return None if match is None or match["test"] not in MODEL_OF else (match["test"], match["arm"], int(match["k"]), int(match["seed"]))


def trained_parameters(config: dict, model: str, steps: int) -> tuple[int, int]:
    """(selection, weights): the trained numbers a run's mask holds. Selection: one threshold or gate a neuron (or a
    threshold a layer), counted when they were trained in this run or in the run it starts from. Weights: the
    add-on's matrices, scalars and offsets."""
    setting = neurons.MODELS[model]
    trainable, d, layers = config["trainable"], D_MODEL[model], setting.n_layers
    mask = trainable["mask"]
    selection = 0
    trained_here = steps > 0 and trainable.get("train", "mask") in ("mask", "both")
    if mask["kind"] in ("threshold", "hard_concrete") and (trained_here or config["run"].get("init_from")):
        selection = layers * (1 if mask.get("per") == "layer" else setting.n_neurons)
    form = trainable.get("correction")
    weights = {None: 0, "linear": d * d + d, "recon": d * d + d, "recon_skip": 2 * d * d + d, "scale": 1 + d}[form] * layers
    return selection, weights


def threshold_rate(config: dict, steps: int, source: dict | None) -> float | None:
    """The rate the run's thresholds were trained at: its own, or that of the run it starts from (``source``, that
    run's config); None if it has no learned thresholds or they were never trained."""
    trainable = config["trainable"]
    if trainable["mask"]["kind"] != "threshold":
        return None
    trains = steps > 0 and trainable.get("train", "mask") in ("mask", "both")
    if trains:
        return float(config["optim"]["lr"])   # also a run that goes on from another's mask: its own rate is the last
    if config["run"].get("init_from"):
        return None if source is None else threshold_rate(source, 1, None)
    return None


def rate_text(config: dict, steps: int, source: dict | None) -> str:
    """The rate, as the row gives it: the thresholds' (from the source run for a mask scored again or built on), and
    the add-on's where there is one."""
    trainable = config["trainable"]
    train = trainable.get("train", "mask")
    thresholds = threshold_rate(config, steps, source)
    parts = []
    if thresholds is not None:
        before = threshold_rate(source, 1, None) if source is not None and config["run"].get("init_from") else None
        went_on = before is not None and steps > 0 and train in ("mask", "both")
        parts.append(f"{before:g}, then {thresholds:g}" if went_on else f"{thresholds:g}")
    elif steps > 0 and train in ("mask", "both"):
        parts.append(f"{float(config['optim']['lr']):g}")   # hard-concrete gates
    if trainable.get("correction") and steps > 0:
        add_on = trainable.get("correction_lr") if train == "both" else config["optim"]["lr"]
        parts.append(f"add-on {float(add_on):g}")
    return "; ".join(parts) or "none"


def steps_text(steps: int, source_steps: int | None) -> str:
    if source_steps is None:
        return f"{steps:,}"
    return f"{source_steps:,}" if steps == 0 else f"{source_steps:,} + {steps:,}"


# ------------------------------------------------------------------------------------------- a cell

FLAGS = {"1": "one seed", "b": "off budget in training: a run's count as it ran is more than 1% from K",
         "s": "superseded: the same arm has doubled-length or retuned runs in this cell, or the run was set aside",
         "r": "run before the rate fix: thresholds trained at 0.1 in a cell where the rate choice kept 0.01",
         "u": "scored as it ran, not at a matched count (a T3 run never scored again)",
         "x": "the matched count is itself more than 1% from K", "f": "a run of this cell has no result"}


def cell_flags(runs: list[dict], k: int, kept_rate: float | None, superseded: bool, failed: bool = False) -> str:
    """``runs``: each with ``final`` and ``threshold_rate``. The flags of ``FLAGS`` that apply, in a fixed order."""
    flags = ""
    if len(runs) == 1:
        flags += "1"
    if any(abs(r["final"]["eval"]["active"] - k) > neurons.ON_TARGET * k for r in runs):
        flags += "b"
    if superseded:
        flags += "s"
    if kept_rate == neurons.SLOW_RATE and any(r["threshold_rate"] == neurons.LR for r in runs):
        flags += "r"
    if any("eval_matched" not in r["final"] for r in runs):
        flags += "u"
    elif any(not neurons.on_target(r["final"]["eval_matched"], k) for r in runs):
        flags += "x"
    if failed:
        flags += "f"
    return flags


def scored(final: dict) -> dict:
    return final.get("eval_matched", final["eval"])


def mean_spread(values: list[float], digits: int = 4) -> str:
    mean = statistics.fmean(values)
    return f"{mean:.{digits}f}" if len(values) < 2 else f"{mean:.{digits}f} ± {statistics.stdev(values):.{digits}f}"


def count_text(n: int) -> str:
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n:,}"
