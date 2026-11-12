"""T5, the toy faithfulness test, as run configs and as a reading of each run.

The toy model computes (a XOR b) AND (c XOR d) in two layers (``lsae.toy``). Every arm is a
JumpReLU transcoder with 32 latents per layer, trained on all sixteen inputs.

- ``plt``: per-layer transcoders (a latent writes to its own layer only).
- ``clt``: a cross-layer transcoder. Both have the same sparsity penalty: a coefficient on
  the L0 count, ramped from zero.
- ``clt-floor``: ``clt`` with one multiplier holding second-layer L0 at or above the
  per-layer transcoders' second-layer L0.
- ``clt-budget-floors``: no penalty; a budget on total L0 (the per-layer transcoders'
  total) and a floor on each layer's L0 (theirs), each enforced by a multiplier.
  The floors are the per-layer transcoders' median L0 over seeds, and the budget their sum.
  They were first taken as the mean (0.9875 and 0.25, budget 1.2375). On sixteen inputs L0
  moves in steps of 1/16, so those floors need 1.0 and 0.25, which is above that budget: no
  transcoder could meet all three, and in those ten runs the multipliers grew without
  settling. That version is kept under ``runs/_superseded`` and is not read.
- ``clt-tanh``, ``clt-tanh-separate``: the penalty of the post the toy comes from (tanh of
  activation times decoder norm) with the norm of the latent's joined decoder weights, and
  with the post's proposed fix, a separate norm per target layer.

The post gives no hyperparameters. Those here were chosen on two seeds so that the first
two arms reproduce what the post reports (the cross-layer transcoder accurate with a
silent second layer, the per-layer one with an active second layer); the count penalty
did that, the tanh penalty did not become sparse at any coefficient tried.
"""

import json
import statistics
from pathlib import Path

SEEDS = tuple(range(10))
STEPS = 15000
N_LATENTS = 32
PENALTY = 0.03
RAMP_STEPS = 5000
TANH_PENALTY = 0.1
FLOOR_STEP = 0.05  # multiplier step for the floors and the budget; proportional gain 10 times it
STATIC_ARMS = ("plt", "clt", "clt-tanh", "clt-tanh-separate")
TRUE_RATE = 4 / 16  # the model's own second-layer neuron is active on four of the sixteen inputs
DERIVED_ARMS = ("clt-floor", "clt-budget-floors")


def _penalty(count: str, coefficient: float) -> dict:
    return {"count": count, "target": 1.0, "sense": "upper", "penalty": {"kind": "linear"},
            "controller": {"kind": "ramp", "value": coefficient, "warmup_steps": RAMP_STEPS}}


def _multiplier(count: str, target: float, sense: str) -> dict:
    return {"count": count, "target": float(target), "sense": sense, "penalty": {"kind": "hinge", "rho": 0.0},
            "controller": {"kind": "pi", "step_size": FLOOR_STEP, "proportional_gain": 10 * FLOOR_STEP, "initial": 0.0}}


def config(arm: str, seed: int, floors: list[float] | None = None) -> dict:
    c = {
        "run": {"name": f"t5-{arm}-s{seed}", "test": "t5", "arm": arm, "seed": seed, "out_dir": "runs", "device": "cpu"},
        "model": {"name": "toy-xor-and"},
        "site": None,
        "data": {"kind": "toy", "steps": STEPS},
        "trainable": {"kind": "clt", "n_latents": N_LATENTS, "cross_layer": arm != "plt", "bias": False,
                      "activation": {"kind": "jumprelu", "bandwidth": 1.0, "initial_threshold": 0.03},
                      "normalise": {"kind": "unit_mean_sq", "batches": 1},
                      "aux": None, "tanh_scale": 4.0, "dead_tokens": 16 * 1000},
        "objective": {"terms": [_penalty("l0", PENALTY)]},
        "optim": {"lr": 3e-3, "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine", "warmup_steps": 100,
                  "min_lr_factor": 0.1, "max_grad_norm": None, "train_contexts": 0},
        "log": {"every_steps": 100, "checkpoint_every_steps": None},
        "eval": None,
    }
    if arm in ("plt", "clt"):
        return c
    if arm == "clt-tanh":
        c["objective"]["terms"] = [_penalty("tanh_joined", TANH_PENALTY)]
    elif arm == "clt-tanh-separate":
        c["objective"]["terms"] = [_penalty("tanh_separate", TANH_PENALTY)]
    elif arm in DERIVED_ARMS:
        if floors is None:
            raise ValueError(f"arm {arm} needs the per-layer transcoders' L0 by layer as floors")
        if arm == "clt-floor":
            c["objective"]["terms"].append(_multiplier("l0_l1", floors[1], "lower"))
        else:
            c["objective"]["terms"] = [_multiplier("l0", sum(floors), "upper")] + [
                _multiplier(f"l0_l{layer}", floor, "lower") for layer, floor in enumerate(floors)]
    else:
        raise ValueError(f"unknown T5 arm {arm!r}")
    return c


def static_configs() -> list[dict]:
    return [config(arm, seed) for arm in STATIC_ARMS for seed in SEEDS]


def derived_configs(runs_dir: str | Path) -> list[dict]:
    """The floor arms, once every per-layer run has finished: floors are their median L0 by layer."""
    runs = Path(runs_dir)
    per_layer = []
    for seed in SEEDS:
        path = runs / f"t5-plt-s{seed}" / "final.json"
        if not path.exists():
            return []
        per_layer.append(json.loads(path.read_text())["eval"]["l0_per_layer"])
    floors = [statistics.median(run[layer] for run in per_layer) for layer in range(2)]
    return [config(arm, seed, floors=floors) for arm in DERIVED_ARMS for seed in SEEDS]


def classify(result: dict) -> str:
    """How one run's replacement model computes the answer."""
    if result["replacement_accuracy"] < 1.0:
        return "inaccurate"
    features = result["layer1_features"]
    spurious = any(not f["fires_only_on_true_cases"] for f in features)
    if result["ablation_matches_model"] and not spurious:
        if any(f["matches_and"] for f in features):
            return "faithful, one AND latent"
        return "faithful, AND split over several latents"
    if result["ablated_accuracy"] == 1.0:
        return "shortcut with spurious second-layer latents" if spurious else "shortcut"
    return "partly shortcut"


def summarise(finals: list[dict]) -> list[dict]:
    """One row per arm, in the order the arms are defined: how its seeds are classified, and their means."""
    rows = []
    for arm in STATIC_ARMS + DERIVED_ARMS:
        members = sorted((f for f in finals if f["arm"] == arm), key=lambda f: f["seed"])
        if not members:
            continue
        kinds: dict[str, int] = {}
        for final in members:
            kind = classify(final["eval"])
            kinds[kind] = kinds.get(kind, 0) + 1
        evals = [f["eval"] for f in members]
        rows.append({
            "arm": arm, "seeds": len(members), "kinds": kinds,
            "faithful": sum(n for kind, n in kinds.items() if kind.startswith("faithful")),
            "l0": [statistics.fmean(e["l0_per_layer"][layer] for e in evals) for layer in range(2)],
            "accuracy": statistics.fmean(e["replacement_accuracy"] for e in evals),
            "ablated": statistics.fmean(e["ablated_accuracy"] for e in evals),
            "share": statistics.fmean(e["layer1_share_of_output"] for e in evals),
            "floor_met": sum(e["l0_per_layer"][1] >= TRUE_RATE - 1e-9 for e in evals),
        })
    return rows
