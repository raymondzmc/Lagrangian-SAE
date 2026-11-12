"""T3, the neuron-basis pilot, as run configs and as reading rules.

GPT-2 small: 12 layers of 3,072 MLP neurons. A budget K is the mean number of neurons
kept per token over all layers.

The plan repeats the test on a model with gated MLPs if GPT-2 is promising. That model is
Qwen2.5-0.5B (24 layers of 4,864 gated neurons; setting ``QWEN``, runs named ``t3q-...``):
the plan names Gemma, whose weights need a Hugging Face login, and no login is put on a
rented machine. The same arms at the same shares of its neurons; contexts of 256 tokens,
8 per step, because its vocabulary of 151,936 makes the next-token distribution of a longer
batch too large for the GPU; 5,000 steps (10.2M tokens). One threshold per neuron for both
signs of its activation.

Arms (all at the same budget, each with three data-order seeds):

- ``M-dual``: learned thresholds under one uncapped multiplier on the total.
- ``M-fixed-x{m}``: learned thresholds with a constant coefficient on the count, at m times
  the coefficient the multiplier of ``M-dual`` implies (derived from its run).
- ``M-pct``: thresholds left at their per-neuron percentiles. No training.
- ``topk-uniform``: the k = K / 12 largest magnitudes in every layer. No training. Also run
  a little below and above each budget, so that every other arm can be compared with it at
  that arm's own realised sparsity.
- ``topk-realloc``: per-layer top-k with each layer's k taken from ``M-dual`` (derived).
- ``topk-pooled``: the K largest per token over all layers, on activations divided by each
  neuron's scale. No training.
- ``topk-uniform-zero``: ``topk-uniform`` with dropped neurons at zero, one seed, for the record.
- ``topk-contrib`` and ``topk-pooled-contrib``: not in the plan. The two top-k baselines with
  neurons ranked by magnitude times the norm of their output weights, the size of what
  dropping a neuron removes from the residual stream. Added on 2026-11-12 after the learned
  mask's runs and the plan's untrained baselines had been read: every one of the plan's
  controls ranks neurons without regard to how much their output matters, so none of them
  could show whether the learned mask's gain is more than that. The plan's rules are applied
  to the plan's controls; the outcome with these two included is given beside it.

A change to the plan, made on 2026-11-12 before any T3 run: the plan zeroes a dropped
neuron. GPT-2's neurons are GELU units that sit a little below zero when off, and on a
sample of real activations zeroing all but the top 2% to 10% cost 2.5 to 3.1 nats of KL in
every arm. Here a dropped neuron takes its mean activation and magnitude is measured from
that mean; uniform top-k then cost 2.2, 1.9 and 1.3 nats on the same sample. Both are far
from preserving the model, so the report gives absolute KL beside the improvements.

Reading (experiments.md, T3). "Improvement" is ``1 - KL(arm) / KL(uniform top-k)`` with the
uniform baseline's KL interpolated, in log count, at the arm's realised number of active
neurons. Where the plan left a rule open, the choice made here was fixed before any T3 run:

- a claim that the learned mask improves by at least x must hold in every seed, so its
  improvement at a budget is the smallest over seeds;
- a control is "within 5 points" at a budget when its mean improvement over seeds is less
  than 5 points below the learned mask's mean;
- rule 2 applies when that happens for some control at two or more of the three budgets.

The plan's separate question, whether the fixed-coefficient sweep matches the multiplier at
equal sparsity, is read the same way (fixed on 2026-11-12, before any fixed-coefficient run
was looked at): the sweep's KL is interpolated at the multiplier's realised sparsity, and it
"matches" at a budget when its mean improvement is within 5 points of the multiplier's.
"""

import math
import re
import statistics
from dataclasses import dataclass

from lsae.experiments import t1

# sha256 of the Qwen token file as scripts/build_tokens.py --from-file writes it (43,000 contexts of 256 tokens)
QWEN_TOKEN_SHA256 = "c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373c777cf5"


@dataclass(frozen=True)
class Setting:
    """What changes with the model: its size, its token file, and how much text a step and an evaluation hold."""

    test: str  # run names start with it
    model: str
    n_layers: int
    n_neurons: int
    budgets: tuple[int, ...]  # about 2%, 5% and 10% of all neurons, each a multiple of the number of layers
    token_file: str
    token_sha256: str | None
    train: tuple[int, int]
    val: tuple[int, int]
    test_rows: tuple[int, int]
    train_contexts: int
    pilot_contexts: int
    eval_contexts: int
    pilot_eval_contexts: int
    calibration_batches: int  # batches of 8 contexts that off values, scales and starting thresholds are measured on


GPT2 = Setting(test="t3", model="gpt2", n_layers=12, n_neurons=3072, budgets=(732, 1848, 3684),
               token_file="data/tokens/openwebtext-gpt2-s42.npy", token_sha256=t1.TOKEN_SHA256,
               train=(0, 300000), val=(300000, 301000), test_rows=(301000, 303000),
               train_contexts=20000,  # 2,500 steps of 8 contexts, 20.5M tokens
               pilot_contexts=4800, eval_contexts=200, pilot_eval_contexts=48, calibration_batches=4)
QWEN = Setting(test="t3q", model="Qwen/Qwen2.5-0.5B", n_layers=24, n_neurons=4864, budgets=(2328, 5832, 11664),
               token_file="data/tokens/openwebtext-qwen2.5-c256-s42.npy", token_sha256=QWEN_TOKEN_SHA256,
               train=(0, 40000), val=(40000, 41000), test_rows=(41000, 43000),
               train_contexts=40000,  # 5,000 steps of 8 contexts of 256 tokens, 10.2M tokens
               pilot_contexts=9600, eval_contexts=800, pilot_eval_contexts=192, calibration_batches=16)
SETTINGS = {setting.test: setting for setting in (GPT2, QWEN)}

N_LAYERS, N_NEURONS = GPT2.n_layers, GPT2.n_neurons
BUDGETS = GPT2.budgets  # 61, 154 and 307 neurons per layer: about 2%, 5% and 10% of all
SEEDS = (42, 0, 1)
TRAIN_CONTEXTS = GPT2.train_contexts
BANDWIDTH = 0.2  # in units of a neuron's mean absolute activation
NEIGHBOUR_STEP = 0.06  # the uniform baseline is also run this far below and above each budget
UNTRAINED = ("M-pct", "topk-uniform", "topk-pooled")
CONTROLS = ("M-pct", "topk-realloc", "topk-pooled")  # what needs no training of thresholds
EXTRA_CONTROLS = ("topk-contrib", "topk-pooled-contrib")  # added to the plan's; also untrained
# (multiplier step, learning rate). The first four were run first; 0.03 beat 0.003 by so much
# (KL 0.50 against 1.07 at the same sparsity after 600 steps) that 0.1 was added before choosing.
PILOTS = tuple((eta, lr) for lr in (0.003, 0.03) for eta in (0.01, 0.1)) + ((0.1, 0.1), (0.3, 0.1))
PILOT_CONTEXTS = GPT2.pilot_contexts  # 600 steps


def _base(arm: str, budget: int, seed: int, setting: Setting) -> dict:
    return {
        "run": {"name": f"{setting.test}-{arm}-K{budget}-s{seed}", "test": setting.test, "arm": arm, "seed": seed,
                "out_dir": "runs", "device": "cuda"},
        "model": {"name": setting.model},
        "site": None,
        "data": {
            "token_file": setting.token_file,
            "token_sha256": setting.token_sha256,
            "train": list(setting.train),
            "val": list(setting.val),
            "test": list(setting.test_rows),
            "batch_contexts": 8,
            "drop_first_position": True,
            "order_seed": seed,
        },
        "trainable": {"kind": "neuron_mask", "calibration_batches": setting.calibration_batches, "off_value": "mean",
                      "mask": {"kind": "threshold", "bandwidth": BANDWIDTH, "initial_active": float(budget)}},
        "objective": {"terms": []},
        "optim": {"lr": 0.01, "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine", "warmup_steps": 100,
                  "min_lr_factor": 0.1, "max_grad_norm": None, "train_contexts": 0},
        "log": {"every_steps": 20, "checkpoint_every_steps": None},
        "eval": {"split": "test", "contexts": setting.eval_contexts, "batch_contexts": 8, "spliced_loss": False},
    }


def _need(value, what: str, arm: str):
    if value is None:
        raise ValueError(f"arm {arm} needs {what}")
    return value


def config(arm: str, budget: int, seed: int, *, step_size: float | None = None,
           proportional_gain: float | None = None, lr: float | None = None,
           coefficient: float | None = None, per_layer: list[int] | None = None, setting: Setting = GPT2) -> dict:
    c = _base(arm, budget, seed, setting)
    layers = setting.n_layers
    if arm == "M-pct":
        return c
    if arm in ("topk-uniform", "topk-uniform-zero"):
        if budget % layers:
            raise ValueError(f"a uniform budget must divide by {layers}: {budget}")
        c["trainable"]["mask"] = {"kind": "topk_layer", "k": [budget // layers] * layers}
        if arm == "topk-uniform-zero":
            c["trainable"]["off_value"] = "zero"
    elif arm == "topk-contrib":
        c["trainable"]["mask"] = {"kind": "topk_layer", "k": [budget // layers] * layers, "score": "contribution"}
    elif arm in ("topk-pooled", "topk-pooled-contrib"):
        c["trainable"]["mask"] = {"kind": "topk_pooled", "k": budget}
        if arm == "topk-pooled-contrib":
            c["trainable"]["mask"]["score"] = "contribution"
    elif arm == "topk-realloc":
        c["trainable"]["mask"] = {"kind": "topk_layer", "k": list(_need(per_layer, "a per-layer allocation", arm))}
    elif arm == "M-dual" or arm.startswith("M-pilot"):
        c["optim"].update({"lr": float(_need(lr, "a learning rate", arm)), "train_contexts": setting.train_contexts})
        c["objective"]["terms"] = [{
            "count": "active", "target": float(budget), "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
            "controller": {"kind": "pi", "step_size": float(_need(step_size, "a multiplier step", arm)),
                           "proportional_gain": float(_need(proportional_gain, "a proportional gain", arm)),
                           "initial": 0.0}}]
        if arm.startswith("M-pilot"):
            c["optim"]["train_contexts"] = setting.pilot_contexts
            c["eval"] = {"split": "val", "contexts": setting.pilot_eval_contexts, "batch_contexts": 8, "spliced_loss": False}
    elif arm.startswith("M-fixed-x"):
        c["optim"].update({"lr": float(_need(lr, "a learning rate", arm)), "train_contexts": setting.train_contexts})
        c["objective"]["terms"] = [{
            "count": "active", "target": float(budget), "sense": "upper", "penalty": {"kind": "linear"},
            "controller": {"kind": "fixed", "value": float(_need(coefficient, "a coefficient", arm))}}]
    else:
        raise ValueError(f"unknown T3 arm {arm!r}")
    return c


def neighbours(budget: int, setting: Setting = GPT2) -> tuple[int, int]:
    """Budgets a little below and above, each a multiple of the number of layers."""
    step = max(1, round(NEIGHBOUR_STEP * budget / setting.n_layers)) * setting.n_layers
    return budget - step, budget + step


def static_configs(setting: Setting = GPT2) -> list[dict]:
    """Every T3 run that needs no training and no other run's result."""
    out = []
    for budget in setting.budgets:
        for seed in SEEDS:
            out += [config(arm, budget, seed, setting=setting) for arm in UNTRAINED]
            out += [config("topk-uniform", size, seed, setting=setting) for size in neighbours(budget, setting)]
        out.append(config("topk-uniform-zero", budget, SEEDS[0], setting=setting))
    return out


def extra_configs(setting: Setting = GPT2) -> list[dict]:
    """The two controls added to the plan's, at every budget and seed. No training."""
    return [config(arm, budget, seed, setting=setting) for arm in EXTRA_CONTROLS for budget in setting.budgets
            for seed in SEEDS]


def pilot_configs(setting: Setting = GPT2) -> list[dict]:
    """Short runs at the middle budget that choose the multiplier's step and the learning rate."""
    out = []
    for eta, lr in PILOTS:
        out.append(config(f"M-pilot-eta{eta:g}-lr{lr:g}", setting.budgets[1], SEEDS[0], step_size=eta,
                          proportional_gain=10 * eta, lr=lr, setting=setting))
    return out


def round_allocation(per_layer: list[float], total: int) -> list[int]:
    """Whole neurons per layer that sum to ``total``, each within one of its share (largest remainders)."""
    scaled = [x * total / sum(per_layer) for x in per_layer]
    floors = [math.floor(x) for x in scaled]
    by_remainder = sorted(range(len(scaled)), key=lambda i: scaled[i] - floors[i], reverse=True)
    for i in by_remainder[: total - sum(floors)]:
        floors[i] += 1
    return floors


# ------------------------------------------------------------------ reading


def uniform_kl_at(curve: list[tuple[float, float]], active: float) -> float:
    """KL of the uniform top-k baseline at ``active`` neurons, linear in log count and log KL."""
    points = sorted(curve)
    for count, kl in points:
        if count == active:
            return kl
    below = [p for p in points if p[0] < active]
    above = [p for p in points if p[0] > active]
    if not below or not above:
        raise ValueError(f"{active:.0f} active neurons is outside the uniform baseline's range "
                         f"({points[0][0]:.0f} to {points[-1][0]:.0f})")
    (c0, k0), (c1, k1) = below[-1], above[0]
    weight = (math.log(active) - math.log(c0)) / (math.log(c1) - math.log(c0))
    return math.exp(math.log(k0) + weight * (math.log(k1) - math.log(k0)))


def improvement(kl: float, active: float, uniform_curve: list[tuple[float, float]]) -> float:
    return 1.0 - kl / uniform_kl_at(uniform_curve, active)


def outcome(table: dict[int, dict[str, list[float]]], controls: tuple[str, ...] = CONTROLS) -> str:
    """The first rule that fits. ``table[budget][arm]`` is the arm's improvement in each seed.

    ``controls`` are the untrained arms the rules compare the learned mask with: the plan's,
    unless the two added ones are asked for as well.
    """
    learned_min = {b: min(arms["M-dual"]) for b, arms in table.items()}
    learned_mean = {b: statistics.fmean(arms["M-dual"]) for b, arms in table.items()}
    control_mean = {b: {name: statistics.fmean(values) for name, values in arms.items() if name in controls}
                    for b, arms in table.items()}
    shown = ", ".join(f"K={b}: {learned_min[b]:.0%}" for b in table)

    if all(value < 0.10 for value in learned_min.values()):
        return f"1: improvement over uniform top-k under 10% at every budget ({shown}); drop candidate 4(a)"

    close = {}
    for b, controls in control_mean.items():
        for name, value in controls.items():
            if learned_mean[b] - value < 0.05:
                close.setdefault(name, []).append(b)
    matched = {name: budgets for name, budgets in close.items() if len(budgets) >= 2}
    if matched:
        names = "; ".join(f"{name} at K = {', '.join(map(str, budgets))}" for name, budgets in matched.items())
        return (f"2: an untrained control comes within 5 points of the learned mask ({names}); the gain needs "
                f"no training of thresholds; candidate 4(a) is weak")

    clear = [b for b in table
             if learned_min[b] >= 0.25
             and all(min(l - c for l, c in zip(table[b]["M-dual"], values)) >= 0.10
                     for name, values in table[b].items() if name in controls)]
    if len(clear) >= 2:
        return (f"3: a clear gain at K = {', '.join(map(str, clear))} (at least 25% over uniform top-k and 10 points "
                f"over every untrained control, in every seed; {shown}); candidate 4(a) leads")
    return f"4: moderate ({shown}); report it, it does not lead"


# ------------------------------------------------------------------ from finished runs to the report's numbers

RUN_NAME = re.compile(r"t3q?-(?P<arm>.+)-K(?P<budget>\d+)-s(?P<seed>\d+)")
MATCH_POINTS = 0.05


def read(finals: list[dict]) -> dict:
    """What the T3 report is made of, from the ``final.json`` of every finished T3 run.

    ``rows``: one per budget and arm, with one value per seed. ``table``: the improvements
    ``outcome`` reads. ``fixed``: the fixed-coefficient sweep against the multiplier, one row per
    budget and seed. ``allocation``: the learned mask's mean active neurons by layer.
    ``multiplier``: its multiplier in each seed, averaged over the last 10% of steps.
    """
    runs = {}
    for final in finals:
        match = RUN_NAME.fullmatch(final["run"])
        if match is None or match["arm"].startswith("M-pilot"):
            continue
        runs[match["arm"], int(match["budget"]), int(match["seed"])] = final
    curves: dict[int, list] = {}
    for (arm, _, seed), final in runs.items():
        if arm == "topk-uniform":
            curves.setdefault(seed, []).append((final["eval"]["active"], final["eval"]["kl"]))
    budgets = sorted({budget for arm, budget, _ in runs if arm != "topk-uniform"})

    def gain(final: dict, seed: int) -> float | None:
        try:
            return improvement(final["eval"]["kl"], final["eval"]["active"], curves.get(seed, []))
        except (ValueError, IndexError):
            return None  # no uniform run of this seed on both sides of this sparsity

    rows, table, fixed, allocation, multiplier = [], {}, [], {}, {}
    for budget in budgets:
        for arm in sorted({a for a, b, _ in runs if b == budget}):
            members = {seed: runs[arm, budget, seed] for seed in SEEDS if (arm, budget, seed) in runs}
            row = {"budget": budget, "arm": arm, "seeds": list(members),
                   "active": [f["eval"]["active"] for f in members.values()],
                   "kl": [f["eval"]["kl"] for f in members.values()],
                   "ce_delta": [f["eval"]["ce_delta"] for f in members.values()],
                   "top1": [f["eval"]["top1_agreement"] for f in members.values()],
                   "improvement": [gain(f, seed) for seed, f in members.items()]}
            rows.append(row)
            if arm == "M-dual" or arm in CONTROLS + EXTRA_CONTROLS:
                table.setdefault(budget, {})[arm] = row["improvement"]
            if arm == "M-dual":
                layers = [f["eval"]["active_per_layer"] for f in members.values()]
                allocation[budget] = [statistics.fmean(column) for column in zip(*layers)]
                multiplier[budget] = [f["objective"]["active"]["mean_last_10pct"] for f in members.values()]
        for seed in SEEDS:
            dual = runs.get(("M-dual", budget, seed))
            sweep = sorted((f["eval"]["active"], f["eval"]["kl"]) for (arm, b, s), f in runs.items()
                           if arm.startswith("M-fixed-x") and b == budget and s == seed)
            if dual is None or not sweep:
                continue
            active = dual["eval"]["active"]
            entry = {"budget": budget, "seed": seed, "dual_active": active, "dual_kl": dual["eval"]["kl"],
                     "dual_improvement": gain(dual, seed)}
            try:
                entry["fixed_kl"] = uniform_kl_at(sweep, active)
                entry["how"] = "interpolated"
                at = active
            except ValueError:
                at, entry["fixed_kl"] = min(sweep, key=lambda p: abs(math.log(p[0]) - math.log(active)))
                entry["how"] = f"closest run, at {at:.0f} active; the multiplier's sparsity is not bracketed"
            try:
                entry["fixed_improvement"] = improvement(entry["fixed_kl"], at, curves.get(seed, []))
            except (ValueError, IndexError):
                entry["fixed_improvement"] = None
            fixed.append(entry)
    return {"rows": rows, "table": table, "fixed": fixed, "allocation": allocation, "multiplier": multiplier}


def fixed_verdict(fixed: list[dict]) -> dict[int, str]:
    """Per budget: does the fixed-coefficient sweep match the multiplier at equal sparsity?"""
    out = {}
    for budget in sorted({row["budget"] for row in fixed}):
        gaps = [row["dual_improvement"] - row["fixed_improvement"] for row in fixed
                if row["budget"] == budget and row["dual_improvement"] is not None and row["fixed_improvement"] is not None]
        if not gaps:
            continue
        gap = statistics.fmean(gaps)
        if abs(gap) < MATCH_POINTS:
            out[budget] = f"matches the multiplier ({abs(gap) * 100:.1f} points {'behind' if gap >= 0 else 'ahead'} on average)"
        elif gap > 0:
            out[budget] = f"the multiplier is ahead by {gap * 100:.1f} points"
        else:
            out[budget] = f"the fixed coefficient is ahead by {-gap * 100:.1f} points"
    return out
