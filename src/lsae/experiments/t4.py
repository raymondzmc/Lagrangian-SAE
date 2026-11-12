"""T4, "reproduce a published miss", as run configs.

A cross-layer transcoder on GPT-2 small, all 12 MLP layers, built as in Cross-Layer TopK
(arXiv 2611.09233, sections 3, A and B): no biases, inputs and outputs scaled per layer to
a mean norm of the square root of the width, loss the squared error summed over layers.
4,096 latents per layer. Total budget K = 12 k, with k = 10 and then 20.

Arms:

- ``J-quad-x{m}``: that paper's JumpReLU baseline. Quadratic target-L0 penalty on the total
  with its coefficient ramped from 0 over the first quarter of training to m times the
  paper's 5; kernel width 1.0; thresholds start at exp(-3.5); pre-activation loss 3e-6.
- ``J-dual``: the same transcoder with one multiplier on the total in place of that
  penalty: a hinge on the relative violation and the uncapped proportional-integral
  update. Its budget starts at half of all latents, which is what this transcoder fires
  at initialisation (thresholds near zero, pre-activations centred on zero), and falls by
  a constant factor per step to K over the first quarter. The multiplier's step is chosen
  among ``J-dual-eta{step}``: full-length runs of one cell (k = 10, seed 42) scored on the
  validation split (``t4_derive``).
- ``J-dual-eq``: not in the plan. ``J-dual`` with the budget held from both sides: the
  penalty is the multiplier times the relative distance from the budget, with no hinge, and
  the multiplier may turn negative. Added on 2026-11-12 while the three ``J-dual`` candidates
  were a third of the way through, when all three were under their budget and still
  falling: with the multiplier at zero and the penalty off, total L0 went from 100 to 82 in
  1,200 steps while the reconstruction loss fell. A one-sided budget has nothing to say to a
  count below it. Candidates one decade up (10, 100, 1,000): at a step of 1 the first arm ran
  30% over its moving budget.
- ``PL-TopK``: k latents in every layer.
- ``CL-TopK``: one top-K per token over all layers, scored as in the paper.
  Both top-k arms use the paper's pooled auxiliary loss (coefficient 1/32) and its budget
  warm-up from 10 K over the first quarter.

Where this differs from the paper, for every arm alike:

- 102M tokens in steps of 4 contexts (4,092 tokens), not 3.2B in batches of 32,768 drawn
  from a shuffled buffer. A latent counts as dead after 8.2M tokens without firing, as there.
- Adam at 5e-4 with a 500-step warm-up and a cosine to 10%, not AdamW at 8e-5 with weight
  decay 0.01, a square-root warm-up and a linear decay to 10%. Adam moves a threshold by
  about the learning rate per step, and thresholds that start at 0.03 have to travel
  nearly two units to reach these budgets: at 8e-5 a run this short could not get there
  under any penalty.
- GPT-2 small (12 layers) and 4,096 latents per layer, not Qwen3-8B (36 layers). Position 0
  of every context is dropped, where the paper filters out activations with outlying norms.

The multiplier arm was changed once, on 2026-11-12, after one pilot and before any
full-length run. As first written its budget started at 10 K and came down linearly, and
its step was to be chosen on runs of 5,000 steps with every schedule shortened fivefold.
The one such run made (``t4-J-pilot-eta1-k10-s42``, kept in ``configs/t4-pilot``) showed
that neither works: the transcoder starts at about 23,500 active latents, twenty times
that starting budget, and its thresholds can rise only by about the learning rate per
step, so the count stayed far above the budget for thousands of steps whatever the
multiplier did, and the multiplier, which adds the violation up, passed 30,000. A run
shortened fivefold cannot bring the count down in its first quarter at all. Hence the
budget that starts where the transcoder starts, and candidates of full length.
"""

import json
import math
import re
import statistics
from pathlib import Path

from lsae.experiments import t1

N_LAYERS = 12
N_LATENTS = 4096
KS = (10, 20)  # active latents per layer on average; the total budget is 12 times this
SEEDS = (42, 0, 1)
TRAIN_CONTEXTS = 100000  # 25,000 steps of 4 contexts: 102M tokens
BATCH_CONTEXTS = 4
QUAD_COEFFICIENT = 5.0  # the paper's final value
QUAD_ARMS = {"J-quad-x0.5": 0.5, "J-quad-x1": 1.0, "J-quad-x2": 2.0}
WARMUP_MULTIPLE = 10  # budgets start at 10 times their final value
DEAD_TOKENS = 8_200_000
PILOT_STEPS = (1.0, 10.0, 100.0)  # the multiplier's step; its proportional gain is 10 times the step
MULTIPLIER_ARMS = {"J-dual": PILOT_STEPS, "J-dual-eq": (10.0, 100.0, 1000.0)}  # each arm's candidate steps
INITIAL_L0 = N_LAYERS * N_LATENTS / 2  # where the multiplier arm's budget starts


def _base(arm: str, k: int, seed: int, train_contexts: int) -> dict:
    total = N_LAYERS * k
    quarter = train_contexts // BATCH_CONTEXTS // 4
    return {
        "run": {"name": f"t4-{arm}-k{k}-s{seed}", "test": "t4", "arm": arm, "seed": seed,
                "out_dir": "runs", "device": "cuda"},
        "model": {"name": "gpt2"},
        "site": None,
        "data": {
            "token_file": "data/tokens/openwebtext-gpt2-s42.npy",
            "token_sha256": t1.TOKEN_SHA256,
            "train": [0, 300000],
            "val": [300000, 301000],
            "test": [301000, 303000],
            "batch_contexts": BATCH_CONTEXTS,
            "drop_first_position": True,
            "order_seed": seed,
        },
        "trainable": {
            "kind": "clt", "n_latents": N_LATENTS, "cross_layer": True, "bias": False,
            "activation": {"kind": "cross_layer_topk", "k": total, "warmup_from": WARMUP_MULTIPLE * total,
                           "warmup_steps": quarter},
            "normalise": {"kind": "mean_norm_sqrt_d", "batches": 8},
            "aux": {"kind": "auxk", "k": total, "coefficient": 1 / 32, "dead_tokens": DEAD_TOKENS},
            "tanh_scale": None,
            "dead_tokens": DEAD_TOKENS,
        },
        "objective": {"terms": []},
        "optim": {"lr": 5e-4, "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine", "warmup_steps": 500,
                  "min_lr_factor": 0.1, "max_grad_norm": None, "train_contexts": train_contexts},
        "log": {"every_steps": 20, "checkpoint_every_steps": None},
        "eval": {"split": "test", "contexts": 200, "batch_contexts": BATCH_CONTEXTS, "spliced_loss": False},
    }


def config(arm: str, k: int, seed: int, *, step_size: float | None = None,
           proportional_gain: float | None = None, train_contexts: int = TRAIN_CONTEXTS) -> dict:
    c = _base(arm, k, seed, train_contexts)
    total = N_LAYERS * k
    quarter = train_contexts // BATCH_CONTEXTS // 4
    if arm == "CL-TopK":
        return c
    if arm == "PL-TopK":
        c["trainable"]["activation"] = {"kind": "layer_topk", "k": k, "warmup_from": WARMUP_MULTIPLE * k,
                                        "warmup_steps": quarter}
        return c
    # the JumpReLU arms
    c["trainable"]["activation"] = {"kind": "jumprelu", "bandwidth": 1.0, "initial_threshold": math.exp(-3.5)}
    c["trainable"]["aux"] = {"kind": "preact", "coefficient": 3e-6}
    term = {"count": "l0", "target": float(total), "sense": "upper"}
    if arm in QUAD_ARMS:
        term.update({"penalty": {"kind": "quadratic_target"},
                     "controller": {"kind": "ramp", "value": QUAD_ARMS[arm] * QUAD_COEFFICIENT, "warmup_steps": quarter}})
    elif arm.split("-eta")[0] in MULTIPLIER_ARMS:
        if step_size is None or proportional_gain is None:
            raise ValueError(f"arm {arm} needs the multiplier's step and proportional gain, chosen by a pilot")
        two_sided = arm.split("-eta")[0] == "J-dual-eq"
        term.update({"penalty": {"kind": "relative"} if two_sided else {"kind": "hinge", "rho": 0.0},
                     "controller": {"kind": "pi", "step_size": float(step_size),
                                    "proportional_gain": float(proportional_gain), "initial": 0.0},
                     "target_warmup": {"start": float(INITIAL_L0), "steps": quarter, "shape": "geometric"}})
        if two_sided:
            term["controller"]["signed"] = True
    else:
        raise ValueError(f"unknown T4 arm {arm!r}")
    c["objective"]["terms"] = [term]
    return c


def static_configs() -> list[dict]:
    """Every T4 run that does not wait for the pilot. The top-k arms and J-quad at x1 get three
    seeds; the other two coefficients of J-quad one seed."""
    out = []
    for k in KS:
        for seed in SEEDS:
            out += [config(arm, k, seed) for arm in ("PL-TopK", "CL-TopK", "J-quad-x1")]
        out += [config(arm, k, SEEDS[0]) for arm in ("J-quad-x0.5", "J-quad-x2")]
    return out


def pilot_configs(arm: str = "J-dual") -> list[dict]:
    """A multiplier arm at k = 10, seed 42 with each of its candidate steps, scored on the validation split."""
    out = []
    for step in MULTIPLIER_ARMS[arm]:
        c = config(f"{arm}-eta{step:g}", KS[0], SEEDS[0], step_size=step, proportional_gain=10 * step)
        c["eval"]["split"] = "val"
        out.append(c)
    return out


def timing_configs() -> list[dict]:
    """The two top-k arms for 300 steps, to cost the full runs before launching them."""
    out = []
    for arm in ("CL-TopK", "PL-TopK"):
        c = config(arm, KS[0], SEEDS[0], train_contexts=1200)
        c["run"].update({"name": f"t4-time-{arm}-k{KS[0]}-s{SEEDS[0]}", "test": "t4-timing"})
        out.append(c)
    return out


# ------------------------------------------------------------------ reading the outcome
#
# experiments.md, T4, read one budget at a time. Where the plan left a rule open, the choice
# was fixed on 2026-11-12, before any full-length T4 run had finished:
#
# - "off by" is taken on the test split, run by run;
# - an arm is "more than 10% off" when every one of its runs is, "within 3%" when every one
#   of its runs is, and the multiplier arm is "under 2%" when every one of its runs is;
# - "worse than cross-layer TopK by more than the spread across seeds": the difference of the
#   two arms' mean error exceeds the larger of their ranges over seeds;
# - "more than 10% of latents dead": the mean over seeds of the share that had not fired for
#   8.2M tokens when training ended.

READ_ARMS = (*QUAD_ARMS, *MULTIPLIER_ARMS, "PL-TopK", "CL-TopK")
RUN_NAME = re.compile(r"t4-(?P<arm>.+)-k(?P<k>\d+)-s(?P<seed>\d+)")
OFF_MISS, OFF_HIT, OFF_DUAL, DEAD_LIMIT = 0.10, 0.03, 0.02, 0.10


def off_by(l0: float, budget: float) -> float:
    return abs(l0 - budget) / budget


def read(runs_dir: str | Path) -> dict[int, dict[str, dict]]:
    """Per k and arm, one value per seed (in the order of ``SEEDS``) of what the report needs."""
    found: dict = {}
    for path in sorted(Path(runs_dir).glob("t4-*/final.json")):
        final = json.loads(path.read_text())
        match = RUN_NAME.fullmatch(final["run"])
        if match is None or match["arm"] not in READ_ARMS or final.get("test") != "t4":
            continue
        found[int(match["k"]), match["arm"], int(match["seed"])] = (final, path.parent)
    out: dict = {}
    for k, arm in sorted({(k, arm) for k, arm, _ in found}):
        entry = {"seeds": [], "l0": [], "off_by": [], "fvu": [], "dead": [], "never_fired": [], "multiplier": [],
                 "l0_per_layer": [], "fvu_per_layer": []}
        layers_l0, layers_fvu = [], []
        for seed in SEEDS:
            if (k, arm, seed) not in found:
                continue
            final, run_dir = found[k, arm, seed]
            logged = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
            dead = [row["dead_frac"] for row in logged if "dead_frac" in row]
            entry["seeds"].append(seed)
            entry["l0"].append(final["eval"]["l0"])
            entry["off_by"].append(off_by(final["eval"]["l0"], N_LAYERS * k))
            entry["fvu"].append(final["eval"]["fvu"])
            entry["dead"].append(dead[-1] if dead else None)
            entry["never_fired"].append(final["eval"]["dead_frac"])
            entry["multiplier"].append(final["objective"].get("l0", {}).get("mean_last_10pct"))
            layers_l0.append(final["eval"]["l0_per_layer"])
            layers_fvu.append(final["eval"]["fvu_per_layer"])
        entry["l0_per_layer"] = [list(column) for column in zip(*layers_l0)]    # [layer][seed]
        entry["fvu_per_layer"] = [list(column) for column in zip(*layers_fvu)]
        out.setdefault(k, {})[arm] = entry
    return out


def outcome(arms: dict[str, dict], multiplier: str = "J-dual") -> list[str]:
    """The reading rules that apply to one budget's arms, the main one first.

    ``multiplier`` is the arm read as the plan's J-dual: the one-sided budget, or the two-sided one.
    """
    quad = {name: arms[name]["off_by"] for name in QUAD_ARMS if name in arms}
    if not quad:
        return ["no J-quad run has finished"]
    span = f"{min(min(v) for v in quad.values()):.1%} to {max(max(v) for v in quad.values()):.1%}"
    every_miss = all(min(values) > OFF_MISS for values in quad.values())
    hits = [name for name, values in quad.items() if max(values) <= OFF_HIT]
    if every_miss:
        baseline = f"J-quad is more than 10% off at every coefficient ({span})"
    elif len(hits) == len(quad):
        baseline = f"J-quad is within 3% at every coefficient ({span})"
    elif hits:
        baseline = (f"J-quad is within 3% at {', '.join(hits)} only, of {len(quad)} coefficients tried ({span} over all); "
                    f"what survives is one run instead of a sweep")
    else:
        baseline = f"J-quad is {span} off"
    dual = arms.get(multiplier)
    if dual is None:
        return [f"{baseline}; {multiplier} has not finished, so nothing is concluded yet"]
    worst = max(dual["off_by"])
    if worst >= OFF_DUAL:
        return [f"the controller needs work: {multiplier} is {worst:.1%} off its budget in its worst seed, so nothing else is "
                f"concluded ({baseline})"]
    reached = f"{multiplier} is at most {worst:.1%} off"
    if every_miss:
        lines = [f"holds: the miss is reproduced and removed. {baseline}; {reached}"]
    elif len(hits) == len(quad):
        lines = [f"not reproduced: {baseline}; {reached}"]
    elif hits:
        lines = [f"a sweep can hit the target: {baseline}; {reached}"]
    else:
        lines = [f"partial: {baseline}; {reached}"]
    reasons = []
    reference = arms.get("CL-TopK")
    if reference is not None:
        gap = statistics.fmean(dual["fvu"]) - statistics.fmean(reference["fvu"])
        spread = max(max(dual["fvu"]) - min(dual["fvu"]), max(reference["fvu"]) - min(reference["fvu"]))
        if gap > spread:
            reasons.append(f"its error is {gap:.4f} above cross-layer TopK's, more than the spread across seeds ({spread:.4f})")
    dead = [value for value in dual["dead"] if value is not None]
    if dead and statistics.fmean(dead) > DEAD_LIMIT:
        reasons.append(f"{statistics.fmean(dead):.0%} of its latents are dead")
    if reasons:
        lines.append("hitting the budget is not enough: " + " and ".join(reasons) + "; firing-rate constraints are the next step")
    return lines
