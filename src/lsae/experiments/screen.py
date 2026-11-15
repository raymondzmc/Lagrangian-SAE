"""A small-scale screen of ways to train a dictionary under a multiplier-held L0 budget.

Not in the week-1 plan. Asked for by the lead author on 2026-11-12, after T1: find, at a
scale that costs nothing, three methods that keep the Lagrangian formulation and are
worth a full-scale run.

The testbed. Pythia-70M, the residual stream entering block 2 of 6, 4,096 latents, 5,000
steps of 32 contexts of 128 tokens (20.3M tokens; T1 was 24,576 latents on 307M). Every
other setting is T1's, with the lengths that T1 states in steps or tokens scaled by the
same factor: learning-rate warm-up, the tokens after which a latent counts as dead, the
start and memory of BatchTopK's running threshold. Training activations are read from a
half-precision cache on disk; evaluation runs the model.

Two things were set after the first run on the testbed as first written (arm A, k = 16, one
seed, at block 4; kept in runs/_superseded) and before any comparison was read:

- The site. At blocks 3 and 4 of this model one direction holds about 70% of the centred
  variance (participation ratio of the covariance spectrum 2.0 and 2.2 of 512), and 84% of
  the latents were dead at the end of that run. At block 2 the ratio is 40, close to
  GPT-2 small's 35 at block 4 and of the order of its 116 at block 8, where T1 ran.
- The scale of the loss. A multiplier's step and cap are in units of the loss, and the
  paper's were set for GPT-2 small at layer 8, whose loss is 13.72 times the squared error
  of the normalised activations (T1's fitted scale squared over the width). This model's
  activations are about a tenth of that size, which made the paper's step ten times coarser
  in effect. The testbed's loss is the same function of the normalised error as T1's:
  summed over dimensions, times 13.72.

Every arm is written as a change to ``A-nocal`` (the paper's method without its threshold
calibration, which T1 found to be the better of the two), so what an arm changes can be
read off ``_apply``.

The reading rule, fixed before any run of the screen:

1. On target: realised L0 on the test split within 3% of k, as in T1.
2. The testbed is used only if it reproduces T1's reading of the arms it shares with T1:
   with three seeds, A-nocal beats A and BatchTopK beats A at both budgets
   (``reading.compare``, paired by seed, margin 0.005 of explained variance). If it does
   not, the runs are doubled in length once; if it still does not, the screen stops.
3. Stage 1, one seed (42), both budgets. A variant goes on if it is on target at both
   budgets and its explained variance is above A-nocal's at both. Of a family's settings
   only the best goes on (largest mean over budgets of its explained variance minus
   BatchTopK's). A stage 1b may combine variants that went on; it is read the same way.
4. Stage 2, three seeds. Each variant is compared with A-nocal and with BatchTopK by
   ``reading.compare`` on explained variance and on the spliced-loss increase (the loss
   decides where they disagree). The variants are ranked by their mean paired difference
   in explained variance from BatchTopK, averaged over budgets.
5. The three candidates are the top three of that ranking that beat A-nocal at one budget
   or more. Each is named with its standing against BatchTopK stated as it is: beats,
   matches, or is beaten. If fewer than three beat A-nocal, fewer are named.
6. Stage 3, one seed: the candidates, A-nocal and BatchTopK at the longest run the token
   file allows (296,000 contexts, 1.85 times) and at twice the width. It is reported as
   the direction of each difference at the larger size; it does not change the ranking.

Tuning is not even: a variant may have up to three settings in stage 1, and A-nocal and
BatchTopK have none. The report says so.

Stage 1b, fixed on 2026-11-12 when the k = 16 half of stage 1 was in and before any of its
own runs. It departs from rule 3 in one way, stated here: two families get settings beyond
their first three, because the best of the three was the one at the edge of the range
(explained variance at k = 16 rose with the kernel's width up to the widest tried, 0.1, and
with the length of the budget's schedule up to the longest tried, 30%). The same thing
happened to T1's arm C and was only noticed afterwards. The rest of stage 1b is two
combinations of settings that were ahead of A-nocal at k = 16. Stage 1b is read by rule 3.

Added to stage 1b the same evening, before any of its runs had finished: a second
hard-concrete family. At k = 16 every variant whose count sent gradient into the encoder
(hard-concrete gates, the ReLU surrogates, the gate gradient passed on) ended far behind
A-nocal, and the hard-concrete runs with 77% and 98% of their latents dead. In the second
family the count's gradient stops at the thresholds, as JumpReLU's does, and the
temperature goes one step lower, the direction that helped.

Stage 1c, fixed when the k = 16 half of stage 1b was in and before any of its own runs.
The one variant ahead of BatchTopK on both measures at k = 16 was the warm start with the
wide kernel (explained variance 0.8175 against 0.8154, loss increase 0.356 against 0.365,
one seed). Stage 1c varies it one setting at a time: the kernel a step narrower and a
step wider, and the warm start three times as long. Read by rule 3, as its own family
per arm, so each can go on.
"""

import copy
import json
import statistics
from pathlib import Path

from lsae.experiments.reading import LOSS_MARGIN_SHARE, compare, decisive, on_target, run_key

KS = (16, 64)
SEEDS = (42, 0, 1)
SCREEN_SEED = 42

MODEL = "pythia-70m"
SITE = "blocks.2.hook_resid_pre"
TOKEN_FILE = "data/tokens/openwebtext-pythia-c128-s42.npy"
TOKEN_SHA256 = "012232928cf9883f1aa4e4bde8ef45bdf5ca09ecfe73621f260183e50415b67b"  # scripts/build_tokens.py --from-file ... --tokenizer pythia-70m --context-length 128 --contexts 302000
CACHE = "data/cache/pythia-70m-blocks2-resid_pre-c128-train160k.npy"
T1_LOSS_SCALE = 13.72  # T1's out_scale squared over its width: 102.65 ** 2 / 768
TRAIN, VAL, TEST = (0, 160000), (296000, 298000), (298000, 302000)
LONG_TRAIN = (0, 296000)  # the longer runs: every row that is not held out
LONG_CACHE = "data/cache/pythia-70m-blocks2-resid_pre-c128-train296k.npy"

N_LATENTS = 4096
BATCH_CONTEXTS = 32
STEPS = 5000

REFERENCE_ARMS = ("A", "A-nocal", "BatchTopK", "TopK")
STAGE1_ARMS = (
    "bw-0.003", "bw-0.03", "bw-0.1",                 # the kernel's width (A-nocal: 0.01)
    "sched-10", "sched-30", "sched-30-pi",           # the budget starts loose and tightens over that share of training
    "pregrad",                                        # the gate's gradient also reaches the encoder
    "warm-10", "warm-30", "warm-50",                 # BatchTopK for that share of training, then thresholds under the multiplier
    "hc-t0.01", "hc-t0.03",                          # hard-concrete gates at that temperature
    "relu-l1", "relu-tanh10", "relu-tanh30",         # no gate: the multiplier weighs a surrogate of the count
    "auxdual", "BatchTopK-auxdual",                  # a second multiplier holds the dead share under 1%
)

STAGE1B_ARMS = (
    "bw-0.3", "bw-1",                                # the kernel wider still
    "sched-50", "sched-70",                          # the budget tightened over more of training
    "warm-10+bw-0.1", "sched-30+bw-0.1",             # a wide kernel with a warm start, and with a schedule
    "hcsg-t0.01", "hcsg-t0.003",                     # hard-concrete gates whose count does not push on the encoder
)

STAGE1C_ARMS = ("warm-10+bw-0.03", "warm-10+bw-0.3", "warm-30+bw-0.1")

DUAL_STEP = 0.01  # the paper's, per unit of raw L0 excess
SCHEDULE_START = N_LATENTS / 4  # about the L0 of a dictionary whose thresholds start at 0.001
FVU_STEP = 3e-4  # per unit of relative slack: the coefficient reaches arm D's size at k = 16 (about 0.03) in 100 steps
DEAD_TARGET = 0.01
DEAD_STEP = 3e-4  # per unit of relative violation: from 1/32 to about 1 in 200 steps at a 20% dead share


def _base(k: int, seed: int) -> dict:
    """Arm A-nocal on the testbed."""
    return {
        "run": {"name": f"sc-A-nocal-k{k}-s{seed}", "test": "screen", "arm": "A-nocal", "seed": seed,
                "out_dir": "runs", "device": "mps"},
        "model": {"name": MODEL},
        "site": {"input": SITE, "target": SITE},
        "data": {
            "token_file": TOKEN_FILE,
            "token_sha256": TOKEN_SHA256,
            "train": list(TRAIN),
            "val": list(VAL),
            "test": list(TEST),
            "batch_contexts": BATCH_CONTEXTS,
            "drop_first_position": True,
            "order_seed": seed,
            "activation_cache": CACHE,
        },
        "trainable": {
            "kind": "dictionary",
            "n_latents": N_LATENTS,
            "activation": {"kind": "jumprelu", "bandwidth": 0.01, "initial_threshold": 0.001},
            "pre_bias": True,
            "tied_init": True,
            "normalise": {"kind": "unit_mean_sq", "batches": 100},
            "recon": {"space": "normalised", "reduction": "sum", "scale": T1_LOSS_SCALE},
            "calibration": None,
            "aux": {"k": 256, "coefficient": 1 / 32, "dead_tokens": 1_000_000},
        },
        "objective": {"terms": [{
            "count": "l0",
            "target": float(k),
            "sense": "upper",
            "penalty": {"kind": "hinge", "rho": 0.001},
            "controller": {"kind": "dual_ascent", "step_size": DUAL_STEP, "cap": 5.0,
                           "ema_momentum": 0.99, "initial": 0.0},
        }]},
        "optim": {"lr": 5e-4, "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine",
                  "warmup_steps": 333, "min_lr_factor": 0.1, "max_grad_norm": 10.0,
                  "train_contexts": STEPS * BATCH_CONTEXTS},
        "log": {"every_steps": 20, "checkpoint_every_steps": None},
        "eval": {"split": "test", "contexts": 2000, "batch_contexts": BATCH_CONTEXTS, "spliced_loss": True},
    }


def _pi(k: int) -> dict:
    """T1's arm E: the paper's step on the relative violation, proportional gain equal to it."""
    return {"kind": "pi", "step_size": DUAL_STEP * k, "proportional_gain": DUAL_STEP * k, "initial": 0.0}


def _schedule(share: float, steps: int) -> dict:
    return {"start": SCHEDULE_START, "steps": round(share * steps), "shape": "geometric"}


def _dead_term() -> dict:
    return {"count": "dead", "target": DEAD_TARGET, "sense": "upper", "penalty": {"kind": "linear"},
            "controller": {"kind": "pi", "step_size": DEAD_STEP, "proportional_gain": 0.0, "initial": 1 / 32}}


def _apply(c: dict, arm: str, k: int, fvu_target: float | None = None) -> None:
    """Turn A-nocal's config into ``arm``'s, in place. Parts joined by "+" are applied in turn."""
    trainable, term = c["trainable"], c["objective"]["terms"][0]
    steps = c["optim"]["train_contexts"] // c["data"]["batch_contexts"]
    if arm == "A-nocal":
        return
    if arm == "A":
        trainable["calibration"] = {"target_l0": float(k), "batches": 1, "min_threshold": 1e-4}
    elif arm == "TopK":
        trainable["activation"] = {"kind": "topk", "k": k}
        c["objective"]["terms"] = []
    elif arm == "BatchTopK":
        trainable["activation"] = {"kind": "batchtopk", "k": k, "threshold_momentum": 0.99,
                                   "threshold_start_step": steps // 10}
        c["objective"]["terms"] = []
    elif arm.startswith("gthr-"):  # one global threshold under a multiplicative dual step; the suffix is the step
        trainable["activation"] = {"kind": "global_threshold", "k": k, "initial_threshold": 0.001,
                                   "step_size": float(arm.removeprefix("gthr-"))}
        c["objective"]["terms"] = []
    elif arm.startswith("bw-"):
        trainable["activation"]["bandwidth"] = float(arm.removeprefix("bw-"))
    elif arm.startswith("sched-"):
        share, _, controller = arm.removeprefix("sched-").partition("-")
        term["target_warmup"] = _schedule(int(share) / 100, steps)
        if controller == "pi":
            term["penalty"] = {"kind": "hinge", "rho": 0.0}
            term["controller"] = _pi(k)
        elif controller:
            raise ValueError(f"unknown controller in arm {arm!r}")
    elif arm == "pregrad":
        trainable["activation"]["pre_gradient"] = True
    elif arm.startswith("warm-"):
        share = int(arm.removeprefix("warm-")) / 100
        trainable["activation"]["warm_start"] = {"k": k, "steps": round(share * steps), "threshold_momentum": 0.99}
    elif arm.startswith(("hc-t", "hcsg-t")):
        trainable["activation"] = {"kind": "hard_concrete", "temperature": float(arm.split("-t")[1]),
                                   "beta": 2 / 3, "stretch": [-0.1, 1.1], "initial_threshold": 0.001}
        if arm.startswith("hcsg"):  # the count's gradient stops at the thresholds
            trainable["activation"]["penalty_to_encoder"] = False
        _relaxed(term, k, steps)
    elif arm.startswith("relu-"):
        kind = arm.removeprefix("relu-")
        trainable["activation"] = {"kind": "relu", "surrogate": "l1" if kind == "l1" else "tanh",
                                   "tanh_scale": 1.0 if kind == "l1" else float(kind.removeprefix("tanh"))}
        _relaxed(term, k, steps)
    elif arm == "auxdual":
        trainable["aux"]["coefficient"] = 0.0
        c["objective"]["terms"].append(_dead_term())
    elif arm == "fvu":
        # The constraint is on the error, not on the count: a plain L0 penalty whose coefficient rises while the
        # batch's unexplained variance is under the target and falls while it is over. The budget k only labels
        # the run: the target is the error BatchTopK trains to at that k (``fvu_target``).
        if fvu_target is None:
            raise ValueError("arm fvu needs an error target taken from finished BatchTopK runs")
        c["objective"]["terms"] = [{
            "count": "l0", "target": float(fvu_target), "sense": "lower", "penalty": {"kind": "linear"},
            "driven_by": "fvu",
            "controller": {"kind": "pi", "step_size": FVU_STEP, "proportional_gain": 0.0, "initial": 0.0}}]
    else:
        raise ValueError(f"unknown screen arm {arm!r}")


def _relaxed(term: dict, k: int, steps: int) -> None:
    """The plain Lagrangian term for a count that is differentiable: multiplier times the relative distance from the
    budget, under the uncapped update, with the budget tightened over the first fifth of training so that the
    multiplier does not wind up while every latent is still active."""
    term["penalty"] = {"kind": "relative"}
    term["controller"] = _pi(k)
    term["target_warmup"] = _schedule(0.2, steps)


def fvu_target(runs_dir: str | Path, k: int, prefix: str = "sc") -> float:
    """The unexplained variance BatchTopK trains to at budget k: its last tenth of logged steps, averaged over seeds.

    ``prefix`` picks the runs: "sc" for the testbed's own length, "scL" for the longer one."""
    levels = []
    for final in sorted(Path(runs_dir).glob(f"{prefix}-BatchTopK-k{k}-s*/final.json")):
        rows = [json.loads(line) for line in (final.parent / "metrics.jsonl").read_text().splitlines()]
        tail = rows[-max(1, len(rows) // 10):]
        levels.append(statistics.fmean(row["fvu"] for row in tail))
    if not levels:
        raise ValueError(f"no finished BatchTopK run at k={k} in {runs_dir}")
    return statistics.fmean(levels)


def config(arm: str, k: int, seed: int, fvu_target: float | None = None) -> dict:
    c = _base(k, seed)
    for part in arm.split("+"):
        if part == "BatchTopK-auxdual":
            _apply(c, "BatchTopK", k)
            c["trainable"]["aux"]["coefficient"] = 0.0
            c["objective"]["terms"] = [_dead_term()]
        else:
            _apply(c, part, k, fvu_target)
    c["run"]["arm"] = arm
    c["run"]["name"] = f"sc-{arm}-k{k}-s{seed}"
    return c


def configs(arms, seeds=(SCREEN_SEED,), ks=KS) -> list[dict]:
    return [config(arm, k, seed) for arm in arms for k in ks for seed in seeds]


def reference_configs() -> list[dict]:
    return configs(REFERENCE_ARMS, SEEDS)


def stage1_configs() -> list[dict]:
    return configs(STAGE1_ARMS)


def stage1b_configs() -> list[dict]:
    return configs(STAGE1B_ARMS)


GLOBAL_THRESHOLD_ARMS = ("gthr-0.01", "gthr-0.03")


def global_threshold_configs() -> list[dict]:
    """The lead author's suggestion of 2026-11-13, after the screen: at the longer length on a rented GPU, three
    seeds, beside the three-seed stage's runs of A-nocal and BatchTopK. Two steps, fixed before either was run."""
    return [_on_gpu(scaled(config(arm, k, seed), tokens=LONG), f"scG-{arm}-k{k}-s{seed}", "screen-gpu")
            for arm in GLOBAL_THRESHOLD_ARMS for k in KS for seed in SEEDS]


BATCH_CONTEXTS_SWEEP = (8, 128)  # beside the testbed's 32: about 1,000 and 16,000 tokens a step, against 4,000


def batch_configs() -> list[dict]:
    """BatchTopK and the global threshold at a quarter and at four times the batch, same tokens, three seeds.

    Asked for by the lead author on 2026-11-13: BatchTopK's cut is computed from one batch, so its standing may
    depend on the batch's size. Whatever is stated per step keeps its length in tokens: the learning-rate
    warm-up, the start and memory of BatchTopK's running threshold, the global threshold's dual step, the
    logging interval. The learning rate is the same at every size, so a comparison across sizes also
    compares numbers of optimiser steps; the comparison between the two arms at one size does not."""
    out = []
    for arm in ("BatchTopK", "gthr-0.03"):
        for contexts in BATCH_CONTEXTS_SWEEP:
            for k in KS:
                for seed in SEEDS:
                    c = at_batch(scaled(config(arm, k, seed), tokens=LONG), contexts)
                    c["run"]["arm"] = f"{arm}-b{contexts}"
                    out.append(_on_gpu(c, f"scG-{arm}-b{contexts}-k{k}-s{seed}", "screen-gpu"))
    return out


def at_batch(c: dict, contexts: int) -> dict:
    """A config at another batch size and the same tokens: whatever it states per step keeps its length in tokens."""
    c = copy.deepcopy(c)
    ratio = c["data"]["batch_contexts"] / contexts  # steps per step of the config given
    c["data"]["batch_contexts"] = contexts
    c["optim"]["warmup_steps"] = round(c["optim"]["warmup_steps"] * ratio)
    c["log"]["every_steps"] = max(1, round(c["log"]["every_steps"] * ratio))
    activation = c["trainable"]["activation"]
    if activation["kind"] == "batchtopk":
        activation["threshold_start_step"] = round(activation["threshold_start_step"] * ratio)
        activation["threshold_momentum"] = activation["threshold_momentum"] ** (1 / ratio)
    elif activation["kind"] == "global_threshold" and activation.get("step_size") is not None:
        activation["step_size"] = activation["step_size"] / ratio
    if activation.get("warm_start"):
        activation["warm_start"]["steps"] = round(activation["warm_start"]["steps"] * ratio)
        activation["warm_start"]["threshold_momentum"] = activation["warm_start"]["threshold_momentum"] ** (1 / ratio)
    for term in c["objective"]["terms"]:
        if term["controller"]["kind"] != "dual_ascent" or term.get("target_warmup"):
            raise ValueError("only the paper's multiplier, without a budget schedule, has been given a rule for another batch size")
        term["controller"]["step_size"] = term["controller"]["step_size"] / ratio
        term["controller"]["ema_momentum"] = term["controller"]["ema_momentum"] ** (1 / ratio)
    return c


def stage1c_configs() -> list[dict]:
    return configs(STAGE1C_ARMS)


LONG = 1.85  # 9,250 steps: all 296,000 training contexts once


def long_reference_configs() -> list[dict]:
    """The shared arms at the longest run the token file allows: rule 2's second attempt, and the check that
    what separates the arms at 20M tokens still separates them at 38M."""
    return [scaled(c, tokens=LONG) for c in reference_configs()]


def stage2_configs(arms, seeds=SEEDS) -> list[dict]:
    """Rule 4 at the longer length, where rule 2 moved the screen: each arm stage 1 sent on, on three seeds."""
    return [scaled(c, tokens=LONG) for c in configs(arms, seeds)]


# The three-seed stage on a rented GPU, from 2026-11-12 22:45 on the lead author's word (the laptop
# needed 14 minutes a run at the longer length). Everything compared there is run there: the shared
# arms, the three variants stage 1 sent on, and the three neighbours of the leading one from stage
# 1c, which go straight to three seeds at the longer length because a run costs about two minutes.
# The error-targeted arm takes its target from the laptop's longer BatchTopK runs. Activations are
# read from the model, not from a cache.
GPU_ARMS = ("warm-10+bw-0.1", "warm-10", "bw-0.1", "warm-10+bw-0.03", "warm-10+bw-0.3", "warm-30+bw-0.1")
GPU_WIDE_ARMS = ("A-nocal", "BatchTopK", "warm-10+bw-0.1", "warm-10", "bw-0.1")  # rule 6's wider run, also at the longer length


def _on_gpu(c: dict, name: str, test: str) -> dict:
    c = copy.deepcopy(c)
    c["run"].update({"name": name, "test": test, "device": "cuda"})
    c["data"]["activation_cache"] = None
    return c


def gpu_configs(fvu_targets: dict[int, float]) -> list[dict]:
    """Every run of the rented-GPU stage; ``fvu_targets`` maps a budget to the error-targeted arm's target."""
    out = []
    for arm in REFERENCE_ARMS + GPU_ARMS + ("fvu",):
        for k in KS:
            for seed in SEEDS:
                c = scaled(config(arm, k, seed, fvu_target=fvu_targets[k] if arm == "fvu" else None), tokens=LONG)
                out.append(_on_gpu(c, f"scG-{arm}-k{k}-s{seed}", "screen-gpu"))
    for arm in GPU_WIDE_ARMS:
        for k in KS:
            c = scaled(config(arm, k, SCREEN_SEED), tokens=LONG)
            c["trainable"]["n_latents"] *= 2
            out.append(_on_gpu(c, f"scGW-{arm}-k{k}-s{SCREEN_SEED}", "screen-gpu-wide"))
    return out


def scaled(c: dict, *, tokens: float = 1.0, width: float = 1.0) -> dict:
    """A config at a multiple of the testbed's length ("scL-") or width ("scW-"). A longer run draws on the longer split."""
    if (tokens != 1.0) == (width != 1.0):
        raise ValueError("scale the length or the width, one at a time")
    c = copy.deepcopy(c)
    steps = c["optim"]["train_contexts"] // c["data"]["batch_contexts"]
    factor = tokens
    if tokens != 1.0:
        c["data"]["train"] = list(LONG_TRAIN)
        c["data"]["activation_cache"] = LONG_CACHE
        new_steps = round(steps * tokens)
        c["optim"]["train_contexts"] = new_steps * c["data"]["batch_contexts"]
        c["optim"]["warmup_steps"] = round(c["optim"]["warmup_steps"] * factor)
        c["trainable"]["aux"]["dead_tokens"] = round(c["trainable"]["aux"]["dead_tokens"] * factor)
        activation = c["trainable"]["activation"]
        if activation["kind"] == "batchtopk":
            activation["threshold_start_step"] = round(activation["threshold_start_step"] * factor)
        if activation.get("warm_start"):
            activation["warm_start"]["steps"] = round(activation["warm_start"]["steps"] * factor)
        for term in c["objective"]["terms"]:
            if term.get("target_warmup"):
                term["target_warmup"]["steps"] = round(term["target_warmup"]["steps"] * factor)
        c["run"]["name"] = c["run"]["name"].replace("sc-", "scL-", 1)
        c["run"]["test"] = "screen-long"
    if width != 1.0:
        c["trainable"]["n_latents"] = round(c["trainable"]["n_latents"] * width)
        c["run"]["name"] = c["run"]["name"].replace("sc-", "scW-", 1)
        c["run"]["test"] = "screen-wide"
    return c


# ------------------------------------------------------------------ reading the results

_SAYS = {"A beats X": "is beaten by", "X matches A": "matches", "X beats A": "beats"}


def _by_seed(finals: list[dict], arm: str, k: int) -> dict[int, dict]:
    return {f["seed"]: f["eval"] for f in finals if run_key(f)[:2] == (arm, k)}


def against(finals: list[dict], arm: str, reference: str, k: int) -> dict | None:
    """``arm`` set against ``reference`` at budget k on the seeds both have; None when they share none."""
    mine, theirs = _by_seed(finals, arm, k), _by_seed(finals, reference, k)
    seeds = sorted(set(mine) & set(theirs))
    if not seeds:
        return None
    ev = compare({s: theirs[s]["explained_variance"] for s in seeds}, {s: mine[s]["explained_variance"] for s in seeds})
    margin = LOSS_MARGIN_SHARE * statistics.fmean(theirs[s]["ce_delta"] for s in seeds)
    loss = compare({s: theirs[s]["ce_delta"] for s in seeds}, {s: mine[s]["ce_delta"] for s in seeds},
                   higher_is_better=False, margin=margin)
    verdict, disagreed = decisive(ev, loss)
    return {"seeds": len(seeds), "disagreed": disagreed,
            "verdict": f"{_SAYS[verdict]} {reference}" if verdict in _SAYS else f"is not established against {reference}",
            "d_ev": statistics.fmean(mine[s]["explained_variance"] - theirs[s]["explained_variance"] for s in seeds),
            "d_loss": statistics.fmean(mine[s]["ce_delta"] - theirs[s]["ce_delta"] for s in seeds),
            "on_target": all(on_target(mine[s]["l0"], k) for s in seeds)}


def gate(finals: list[dict], ks=KS) -> tuple[bool, list[str]]:
    """Rule 2: whether the testbed reproduces T1's reading of A-nocal and BatchTopK against A, and what it found."""
    rows = {(arm, k): against(finals, arm, "A", k) for arm in ("A-nocal", "BatchTopK") for k in ks}
    if any(row is None or row["seeds"] < 3 for row in rows.values()):
        return False, ["not judged: needs three seeds of A, A-nocal and BatchTopK at both budgets"]
    lines = [f"k={k}: A-nocal {rows['A-nocal', k]['verdict']}; BatchTopK {rows['BatchTopK', k]['verdict']}" for k in ks]
    return all(row["verdict"] == "beats A" for row in rows.values()), lines


def family(arm: str) -> str:
    """Settings of one method share a family: the arm's name up to its first hyphen. A combination is its own."""
    if "+" in arm or arm.startswith("BatchTopK-"):
        return arm
    return arm.split("-")[0]


def _variants(finals: list[dict]) -> list[str]:
    return sorted({run_key(f)[0] for f in finals} - set(REFERENCE_ARMS))


def advancing(finals: list[dict], seed: int = SCREEN_SEED, ks=KS) -> list[str]:
    """Rule 3: the best setting of each family that is on target and above A-nocal at every budget, best first."""
    one_seed = [f for f in finals if f["seed"] == seed]
    best: dict[str, tuple[float, str]] = {}
    for arm in _variants(one_seed):
        rows = [(against(one_seed, arm, "A-nocal", k), against(one_seed, arm, "BatchTopK", k)) for k in ks]
        if any(a is None or b is None or not a["on_target"] or a["d_ev"] <= 0 for a, b in rows):
            continue
        score = statistics.fmean(b["d_ev"] for _, b in rows)
        if family(arm) not in best or score > best[family(arm)][0]:
            best[family(arm)] = (score, arm)
    return [arm for _, arm in sorted(best.values(), reverse=True)]


def ranking(finals: list[dict], ks=KS) -> list[dict]:
    """Rules 4 and 5: variants with three seeds at every budget, by mean distance from BatchTopK in explained variance."""
    out = []
    for arm in _variants(finals):
        versus = {ref: {k: against(finals, arm, ref, k) for k in ks} for ref in ("A-nocal", "BatchTopK")}
        if any(row is None or row["seeds"] < 3 for rows in versus.values() for row in rows.values()):
            continue
        out.append({
            "arm": arm,
            "mean_d_ev": statistics.fmean(row["d_ev"] for row in versus["BatchTopK"].values()),
            "mean_d_loss": statistics.fmean(row["d_loss"] for row in versus["BatchTopK"].values()),
            "on_target": all(row["on_target"] for row in versus["BatchTopK"].values()),
            "standing": {k: row["verdict"] for k, row in versus["BatchTopK"].items()},
            "against_nocal": {k: row["verdict"] for k, row in versus["A-nocal"].items()},
            "candidate": all(row["on_target"] for row in versus["BatchTopK"].values())
                         and any(row["verdict"] == "beats A-nocal" for row in versus["A-nocal"].values()),
        })
    return sorted(out, key=lambda row: row["mean_d_ev"], reverse=True)
