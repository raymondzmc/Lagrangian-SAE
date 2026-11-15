"""Stage 2 of the plan of 2026-11-14 (``plans/2026-11-14-threshold-controller-and-free-gate.md``): does one
global threshold under a normalised dual step, started from BatchTopK's cut, match BatchTopK at every batch size?

The setup is the screen's batch-size sweep: Pythia-70M, 4,096 latents, 37.6M tokens, 8, 32 and 128 contexts a
step, k = 16 and 64, three seeds, rented GPU. Runs are named ``c2-<arm>-k<k>-s<seed>`` and the batch size is part
of the arm's name.

The arms.

- ``gthr-v2-b<n>``: the plan's components A and B. Gain 0.2, elasticity memory 0.99, hand-over after the first
  10% of steps with a memory of 0.99 for the cut. The gain and both memories are per optimiser step at every
  batch size: the plan states them as constants, and whether one setting serves all three sizes is what the
  stage tests. Everything else is BatchTopK's config at that size.
- ``gthr-v2-c<gain>-b32``: the same at a quarter and at two and a half times the gain. Reported, not judged.
- ``gthr-A-cut-b128``: component A without B, the threshold started at the first batch's exact cut.
- ``gthr-0.03-perstep-b128``: the screen's fixed step at 128 contexts with 0.03 a step, where the sweep had
  scaled it to 0.12.
- ``BatchTopK-short-b<n>`` and ``gthr-0.03-short-b<n>``, n = 8 and 32: the sweep's 128-context runs step for
  step (2,312 steps, the same warm-up, threshold start, dual step of 0.12 and steps before a latent counts as
  dead) at a smaller batch. With the first three this separates step size, step count and batch size as the
  reason the fixed step lost at 128 contexts.
- ``warm-10+bw-0.03-b<n>``: the screen's first candidate at 8, 32 and 128 contexts, its per-step lengths
  (warm start, the multiplier's step and memory, learning-rate warm-up) kept equal in tokens.
- ``BatchTopK-b<n>``: the reference in each cell.

Beyond the plan's list, and why: BatchTopK is run again in all six cells and the warm start at 32 contexts
(24 runs). The plan compares at a matched count, which needs each dictionary's checkpoint, and reads the cut
and the elasticity from the log; the sweep's and the screen's runs kept no checkpoint and logged neither.

Every run logs each step when its gate is a global threshold or BatchTopK (the controller's time scale is a
few steps) and is scored twice: as trained, and with the common scale of its gate solved on 2,000 validation
contexts so that L0 = k (``eval_matched``).

How the stage is read, fixed before any of its runs. The plan's words are quoted; what it leaves open is
decided here.

- "Margins. The screen's: 0.005 EV and 5% relative loss increase. A lead counts only if it holds in every
  seed." A candidate is *within both margins* of BatchTopK in a cell when its mean paired difference (same
  seed) in explained variance is no lower than -0.005 and its mean paired difference in loss increase is no
  higher than 5% of BatchTopK's mean loss increase in that cell. It *leads* on a measure when it is past the
  margin in its favour in every seed. Being ahead inside the margin is within the margins.
- "Compare at realised L0 within 1% of k on held-out data. Where a gate has a free scalar, re-solve it at
  evaluation and report L0 before and after." Both arms are compared on their count-matched scores. The
  count as trained is reported beside it.
- "Rule: gthr-v2 is within both margins of BatchTopK in all six cells, with realised L0 within 1% of k."
  The second clause is read as a condition on the controller: gthr-v2's L0 as trained, on the test rows, is
  within 1% of k in every seed of every cell.
- "On a fail: one retry with an adaptive hand-over ... If it still fails only at 128 contexts, continue and
  state the limit in steps. If it fails at 8 or 32 contexts, stop and report." ``after_failure`` says which.

The label of a count's trace (stage 1 asks for it on the sweep's 128-context runs; the same function reads
this stage's), also fixed before any trace was looked at beyond five logged rows of one run. With
e = L0 / k - 1 at each logged step and a band of 5%: the trace *arrives* at its first step inside the band.
After that it is *clean* if it never leaves the band; a *one-sided early excursion* if it leaves on one side
only and is back for good within the first third of the steps after arriving; *ringing* if it leaves on
both sides; and "one-sided, not early" otherwise. A trace that never arrives is named so.

Added on 2026-11-15, after eleven logged rows of one 8-context run of this stage had been looked at and before any
trace of the stage was labelled: the rule was written for runs of 128 contexts, where a logged step is 16,256 tokens.
A single step of 8 contexts is 1,016 tokens and its count scatters by several percent from the batch alone, under any
gate with a threshold. Traces are therefore labelled at one resolution: the mean count over as many consecutive steps
as hold the tokens of one 128-context step (``pooled``).
"""

import statistics

from lsae.experiments import screen
from lsae.experiments.reading import LOSS_MARGIN_SHARE, MARGIN, run_key

KS = screen.KS
SEEDS = screen.SEEDS
BATCHES = (8, 32, 128)
GAIN = 0.2
OTHER_GAINS = (0.05, 0.5)
HAND_OVER_SHARE = 0.1
L0_TOLERANCE = 0.01
MATCH_CONTEXTS = 2000
TRACE_BAND = 0.05

CANDIDATE = "gthr-v2"
REFERENCE = "BatchTopK"
WARM = "warm-10+bw-0.03"


# ----------------------------------------------------------------------------------- configs


def _long(arm: str, k: int, seed: int, contexts: int) -> dict:
    """A screen arm at the longer length and at ``contexts`` a step."""
    return screen.at_batch(screen.scaled(screen.config(arm, k, seed), tokens=screen.LONG), contexts)


def _steps(c: dict) -> int:
    return c["optim"]["train_contexts"] // c["data"]["batch_contexts"]


def _finish(c: dict, arm: str, k: int, seed: int, log_every_step: bool = True) -> dict:
    c = screen._on_gpu(c, f"c2-{arm}-k{k}-s{seed}", "controller")
    c["run"]["arm"] = arm
    if log_every_step:
        c["log"]["every_steps"] = 1
    c["eval"]["matched"] = {"target_l0": float(k), "split": "val", "contexts": MATCH_CONTEXTS, "tolerance": 0.001}
    return c


def _cells(batches=BATCHES):
    return [(contexts, k, seed) for contexts in batches for k in KS for seed in SEEDS]


def _normalised(k: int, seed: int, contexts: int, gain: float = GAIN, hand_over: bool = True) -> dict:
    c = _long(REFERENCE, k, seed, contexts)
    activation = {"kind": "global_threshold", "k": k, "initial_threshold": 0.001, "normalised": {"gain": gain}}
    if hand_over:
        activation["hand_over"] = {"steps": round(HAND_OVER_SHARE * _steps(c))}
    else:
        activation["start_at_first_cut"] = True
    c["trainable"]["activation"] = activation
    return c


def _short(arm: str, k: int, seed: int, contexts: int) -> dict:
    """The 128-context run of ``arm`` step for step, at ``contexts`` a step."""
    c = _long(arm, k, seed, 128)
    steps = _steps(c)
    c["data"]["batch_contexts"] = contexts
    c["optim"]["train_contexts"] = steps * contexts
    c["trainable"]["aux"]["dead_tokens"] = round(c["trainable"]["aux"]["dead_tokens"] * contexts / 128)
    return c


def diagnostic_configs() -> list[dict]:
    """2.1: existing code."""
    out = []
    for contexts, k, seed in _cells((128,)):
        c = _long("gthr-0.03", k, seed, contexts)
        c["trainable"]["activation"]["step_size"] = 0.03
        out.append(_finish(c, f"gthr-0.03-perstep-b{contexts}", k, seed))
    for arm in (REFERENCE, "gthr-0.03"):
        for contexts, k, seed in _cells((8, 32)):
            out.append(_finish(_short(arm, k, seed, contexts), f"{arm}-short-b{contexts}", k, seed))
    for contexts, k, seed in _cells((8, 128)):
        out.append(_finish(_long(WARM, k, seed, contexts), f"{WARM}-b{contexts}", k, seed, log_every_step=False))
    return out


def new_controller_configs() -> list[dict]:
    """2.2: the normalised step with the hand-over in every cell, and without it at 128 contexts."""
    out = [_finish(_normalised(k, seed, contexts), f"{CANDIDATE}-b{contexts}", k, seed) for contexts, k, seed in _cells()]
    out += [_finish(_normalised(k, seed, contexts, hand_over=False), f"gthr-A-cut-b{contexts}", k, seed)
            for contexts, k, seed in _cells((128,))]
    return out


def sensitivity_configs() -> list[dict]:
    """2.3: the gain a factor of four down and two and a half up, at 32 contexts."""
    return [_finish(_normalised(k, seed, contexts, gain=gain), f"{CANDIDATE}-c{gain}-b{contexts}", k, seed)
            for gain in OTHER_GAINS for contexts, k, seed in _cells((32,))]


def reference_configs() -> list[dict]:
    """BatchTopK in every cell, and the warm start at 32 contexts, with checkpoints kept and the new log."""
    out = [_finish(_long(REFERENCE, k, seed, contexts), f"{REFERENCE}-b{contexts}", k, seed) for contexts, k, seed in _cells()]
    out += [_finish(_long(WARM, k, seed, contexts), f"{WARM}-b{contexts}", k, seed, log_every_step=False)
            for contexts, k, seed in _cells((32,))]
    return out


def configs() -> list[dict]:
    return diagnostic_configs() + new_controller_configs() + sensitivity_configs() + reference_configs()


HIGH_K = 128


def high_l0_configs() -> list[dict]:
    """Stage 3a: BatchTopK, the new controller and the warm start at k = 128, 32 contexts a step, three seeds.
    Exploratory by the plan: a difference is reported only if it holds in every seed. Runs are named ``c3-``."""
    out = []
    for seed in SEEDS:
        for arm, c, every_step in ((f"{REFERENCE}-b32", _long(REFERENCE, HIGH_K, seed, 32), True),
                                   (f"{CANDIDATE}-b32", _normalised(HIGH_K, seed, 32), True),
                                   (f"{WARM}-b32", _long(WARM, HIGH_K, seed, 32), False)):
            c = _finish(c, arm, HIGH_K, seed, log_every_step=every_step)
            c["run"].update({"name": f"c3-{arm}-k{HIGH_K}-s{seed}", "test": "high-l0"})
            out.append(c)
    return out


# ----------------------------------------------------------------------------------- reading


def _by_seed(finals: list[dict], arm: str, k: int) -> dict[int, dict]:
    return {f["seed"]: f for f in finals if run_key(f)[:2] == (arm, k)}


def against(finals: list[dict], arm: str, reference: str, k: int, seeds=SEEDS) -> dict | None:
    """``arm`` against ``reference`` at budget k on their count-matched scores; None unless both have every seed."""
    mine, theirs = _by_seed(finals, arm, k), _by_seed(finals, reference, k)
    if not all(seed in mine and seed in theirs for seed in seeds):
        return None
    d_ev = [mine[s]["eval_matched"]["explained_variance"] - theirs[s]["eval_matched"]["explained_variance"] for s in seeds]
    d_loss = [mine[s]["eval_matched"]["ce_delta"] - theirs[s]["eval_matched"]["ce_delta"] for s in seeds]
    loss_margin = LOSS_MARGIN_SHARE * statistics.fmean(theirs[s]["eval_matched"]["ce_delta"] for s in seeds)
    outside = [name for name, is_out in (("explained variance", statistics.fmean(d_ev) < -MARGIN),
                                         ("loss increase", statistics.fmean(d_loss) > loss_margin)) if is_out]
    leads = [name for name, is_lead in (("explained variance", all(d > MARGIN for d in d_ev)),
                                        ("loss increase", all(d < -loss_margin for d in d_loss))) if is_lead]
    if outside:
        standing = "outside the margin on " + " and on ".join(outside)
    elif leads:
        standing = "leads on " + " and on ".join(leads) + " in every seed"
    else:
        standing = "within both margins"
    l0 = [mine[s]["eval"]["l0"] for s in seeds]
    return {"d_ev": statistics.fmean(d_ev), "d_ev_by_seed": d_ev,
            "d_loss": statistics.fmean(d_loss), "d_loss_by_seed": d_loss,
            "d_loss_share": statistics.fmean(d_loss) / (loss_margin / LOSS_MARGIN_SHARE),
            "within": not outside, "lead": bool(leads) and not outside, "standing": standing,
            "l0_as_trained": l0, "l0_matched": [mine[s]["eval_matched"]["l0"] for s in seeds],
            "on_target": all(abs(value - k) <= L0_TOLERANCE * k for value in l0)}


def rule(finals: list[dict]) -> tuple[bool | None, dict]:
    """The stage's rule over the six cells: (passed, cell -> comparison). Passed is None while a cell lacks seeds."""
    cells = {(contexts, k): against(finals, f"{CANDIDATE}-b{contexts}", f"{REFERENCE}-b{contexts}", k)
             for contexts in BATCHES for k in KS}
    if any(row is None for row in cells.values()):
        return None, cells
    return not failing(cells), cells


def failing(cells: dict) -> list[tuple[int, int]]:
    return sorted(cell for cell, row in cells.items() if row is not None and not (row["within"] and row["on_target"]))


def after_failure(failed: list[tuple[int, int]]) -> str:
    retry = "one retry with an adaptive hand-over; if it still fails there, "
    if all(contexts == 128 for contexts, _ in failed):
        return "fails at 128 contexts only: " + retry + "continue and state the limit in steps"
    return "fails at 8 or 32 contexts: " + retry + "stop and report"


def pooled(rows: list[dict], contexts: int) -> list[dict]:
    """A per-step trace as means over the steps that together hold one 128-context step's tokens."""
    size = max(1, 128 // contexts)
    return [{"step": rows[start + size - 1]["step"], "l0": statistics.fmean(row["l0"] for row in rows[start:start + size])}
            for start in range(0, len(rows) - size + 1, size)]


def label_trace(rows: list[dict], k: float, band: float = TRACE_BAND) -> str:
    """What the count did after it first came within ``band`` of its budget; the rule is in the module's docstring."""
    errors = [(row["step"], row["l0"] / k - 1) for row in rows]
    arrived = next((index for index, (_, e) in enumerate(errors) if abs(e) <= band), None)
    if arrived is None:
        return "never arrives"
    after = errors[arrived:]
    out = [(step, e) for step, e in after if abs(e) > band]
    if not out:
        return "clean"
    if any(e > 0 for _, e in out) and any(e < 0 for _, e in out):
        return "ringing"
    first_step, last_step = after[0][0], after[-1][0]
    early = out[-1][0] <= first_step + (last_step - first_step) / 3
    return "one-sided early excursion" if early else "one-sided, not early"
