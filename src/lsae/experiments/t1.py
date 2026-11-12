"""T1, the controlled single-layer grid, as run configs.

Arm A is the paper's method with its published hyperparameters. Every other arm is
written as a change to A, so the difference between two arms can be read off here.
Arms whose coefficient comes from another run's result (B, D, E) take it as an
argument; ``scripts/derive_configs.py`` supplies it from ``runs/``.

Settings shared by all arms: GPT-2 small, layer 8, 24,576 latents, the same token
file and split, position 0 dropped, 8 contexts per step for 300,000 contexts, Adam at
5e-4 with a 2,500-step warm-up and a cosine to 10%, gradient norm clipped at 10, one
scalar input scale, a unit-norm decoder, the auxiliary dead-latent loss, and (unless
the arm says otherwise) thresholds calibrated on the first batch. The seed sets both
the initialisation and the order of the training contexts.
"""

import copy

KS = (16, 64)
SEEDS = (42, 0, 1)
PILOT_SEED = 42

SAE_SITE = {"input": "blocks.8.hook_resid_pre", "target": "blocks.8.hook_resid_pre"}
TRANSCODER_SITE = {"input": "blocks.8.ln2.hook_normalized", "target": "blocks.8.hook_mlp_out"}

STATIC_ARMS = ("A", "A-rho0", "A-nocal", "C-x0.5", "C-x1", "C-x2", "C-nocal", "TopK", "BatchTopK",
               "tc-A", "tc-C-x1", "tc-TopK")
PILOT_ARMS = ("E-pilot-kp1", "E-pilot-kp10", "E-pilot-kp100")
DEPENDENT_ARMS = ("B", "D-lo", "D-mid", "D-hi", "E")

# Arm C: Gemma Scope 2's recipe. Technical paper, section 3.2: bandwidth 0.001, threshold
# initialised at 0.001, sparsity coefficient warmed up linearly from 0 over 50,000 steps of
# 4,096 tokens; eq. 5 for the penalty; summed squared error on inputs of unit mean squared
# norm. The paper gives no value for the coefficient, so the base is SAELens's default, 1.0.
# The warm-up is kept the same length in tokens: 50,000 * 4,096 / (8 * 1,023) is about 25,000 steps.
C_BANDWIDTH = 0.001
C_COEFFICIENT = 1.0
C_WARMUP_STEPS = 25000

# The plan's follow-up when A beats C: "one run of C with A's bandwidth and no warm-up to tell
# which part matters". That run is the first; the other two change one of the two at a time,
# so the answer does not rest on a run that changed both.
FOLLOWUP_ARMS = {"C-bwA-nowarm": {"bandwidth_of_a": True, "warm_up": False},
                 "C-bwA": {"bandwidth_of_a": True, "warm_up": True},
                 "C-nowarm": {"bandwidth_of_a": False, "warm_up": False}}

PAPER_DUAL_STEP = 0.01  # per unit of raw L0 excess; arm E uses it times k on the relative violation

# sha256 of the token files as scripts/build_tokens.py writes them (--contexts 303000 and
# --contexts 256). A run refuses a file with any other hash, so every arm, on whichever
# machine it runs, reads the same contexts.
TOKEN_SHA256 = "928a3df5135eafebcc9016d3a7c0fa5f8478d2da713f2b0c1e414f03deb4a809"
SMOKE_TOKEN_SHA256 = "0b783c021fe68b98de04b4bc437dd28c776d741f34698ded5eb53ecbde000f65"


def _arm_a(k: int, seed: int) -> dict:
    return {
        "run": {"name": f"t1-A-k{k}-s{seed}", "test": "t1", "arm": "A", "seed": seed,
                "out_dir": "runs", "device": "cuda"},
        "model": {"name": "gpt2"},
        "site": dict(SAE_SITE),
        "data": {
            "token_file": "data/tokens/openwebtext-gpt2-s42.npy",
            "token_sha256": TOKEN_SHA256,
            "train": [0, 300000],
            "val": [300000, 301000],
            "test": [301000, 303000],
            "batch_contexts": 8,
            "drop_first_position": True,
            "order_seed": seed,
        },
        "trainable": {
            "kind": "dictionary",
            "n_latents": 24576,
            "activation": {"kind": "jumprelu", "bandwidth": 0.01, "initial_threshold": 0.001},
            "pre_bias": True,
            "tied_init": True,
            "normalise": {"kind": "unit_mean_sq", "batches": 100},
            "recon": {"space": "raw", "reduction": "mean"},
            "calibration": {"target_l0": float(k), "batches": 1, "min_threshold": 1e-4},
            "aux": {"k": 512, "coefficient": 1 / 32, "dead_tokens": 10_000_000},
        },
        "objective": {"terms": [{
            "count": "l0",
            "target": float(k),
            "sense": "upper",
            "penalty": {"kind": "hinge", "rho": 0.001},
            "controller": {"kind": "dual_ascent", "step_size": PAPER_DUAL_STEP, "cap": 5.0,
                           "ema_momentum": 0.99, "initial": 0.0},
        }]},
        "optim": {"lr": 5e-4, "betas": [0.9, 0.999], "eps": 1e-8, "schedule": "cosine",
                  "warmup_steps": 2500, "min_lr_factor": 0.1, "max_grad_norm": 10.0,
                  "train_contexts": 300000},
        "log": {"every_steps": 20, "checkpoint_every_steps": None},
        "eval": {"split": "test", "contexts": 1000, "batch_contexts": 8, "spliced_loss": True},
    }


def _need(value, what: str, arm: str):
    if value is None:
        raise ValueError(f"arm {arm} needs a {what} taken from a finished run")
    return float(value)


def _apply(c: dict, arm: str, k: int, coefficient, proportional_gain) -> None:
    """Turn arm A's config into ``arm``'s, in place."""
    term = c["objective"]["terms"][0]
    trainable = c["trainable"]
    if arm == "A":
        return
    if arm == "A-rho0":
        term["penalty"]["rho"] = 0.0
    elif arm == "A-nocal":
        trainable["calibration"] = None
    elif arm == "B":  # the hinge with a constant coefficient
        term["penalty"] = {"kind": "hinge", "rho": 0.0}
        term["controller"] = {"kind": "fixed", "value": _need(coefficient, "coefficient", arm)}
    elif arm.startswith("C-"):
        scale = float(arm.removeprefix("C-x")) if arm.startswith("C-x") else 1.0
        if arm not in FOLLOWUP_ARMS or not FOLLOWUP_ARMS[arm]["bandwidth_of_a"]:
            trainable["activation"]["bandwidth"] = C_BANDWIDTH
        trainable["recon"] = {"space": "normalised", "reduction": "sum"}
        term["penalty"] = {"kind": "quadratic_target"}
        term["controller"] = {"kind": "ramp", "value": scale * C_COEFFICIENT, "warmup_steps": C_WARMUP_STEPS}
        if arm in FOLLOWUP_ARMS and not FOLLOWUP_ARMS[arm]["warm_up"]:
            term["controller"] = {"kind": "fixed", "value": C_COEFFICIENT}
        if arm == "C-nocal":
            trainable["calibration"] = None
    elif arm in ("D-lo", "D-mid", "D-hi", "D-xlo", "D-xhi"):  # plain L0 penalty; the last two bracket the target
        term["penalty"] = {"kind": "linear"}
        term["controller"] = {"kind": "fixed", "value": _need(coefficient, "coefficient", arm)}
    elif arm == "E" or arm.startswith("E-pilot-kp"):
        step = PAPER_DUAL_STEP * k
        if arm == "E":
            gain = _need(proportional_gain, "proportional gain", arm)
        else:
            gain = float(arm.removeprefix("E-pilot-kp")) * step
            c["optim"]["train_contexts"] = 40000
            c["eval"] = {"split": "val", "contexts": 200, "batch_contexts": 8, "spliced_loss": True}
        term["penalty"] = {"kind": "hinge", "rho": 0.0}
        term["controller"] = {"kind": "pi", "step_size": step, "proportional_gain": gain, "initial": 0.0}
    elif arm == "TopK":
        trainable["activation"] = {"kind": "topk", "k": k}
        trainable["calibration"] = None
        c["objective"]["terms"] = []
    elif arm == "BatchTopK":
        trainable["activation"] = {"kind": "batchtopk", "k": k, "threshold_momentum": 0.999,
                                   "threshold_start_step": 1000}
        trainable["calibration"] = None
        c["objective"]["terms"] = []
    else:
        raise ValueError(f"unknown T1 arm {arm!r}")


def config(arm: str, k: int, seed: int, coefficient: float | None = None,
           proportional_gain: float | None = None) -> dict:
    c = _arm_a(k, seed)
    inner = arm.removeprefix("tc-")
    _apply(c, inner, k, coefficient, proportional_gain)
    if arm.startswith("tc-"):  # same arm on the MLP: read its input, predict its output
        c["site"] = dict(TRANSCODER_SITE)
        c["trainable"]["pre_bias"] = False
        c["trainable"]["tied_init"] = False
    c["run"]["arm"] = arm
    c["run"]["name"] = f"t1-{arm}-k{k}-s{seed}"
    return c


def static_configs() -> list[dict]:
    """Every T1 run that does not depend on another run's result."""
    out = [config(arm, k, seed) for arm in STATIC_ARMS for k in KS for seed in SEEDS]
    out += [config(arm, k, PILOT_SEED) for arm in PILOT_ARMS for k in KS]
    return out


# Not in the plan; added on 2026-11-12 when the plan's three coefficients for arm C were in.
# Explained variance rose as the coefficient fell (0.680, 0.697, 0.710 at k = 16 for 2, 1 and
# 0.5 times the base) with realised L0 still within 1% of the target, so the sweep had not
# reached the recipe's best coefficient. The reason is the base itself: SAELens's default of
# 1 is paired there with a squared error summed over dimensions on activations that are not
# scaled to unit mean squared norm, a reconstruction term hundreds to thousands of times
# larger than this arm's, and the Gemma Scope 2 paper states no coefficient of its own. So
# the base over-weights the penalty here. The extension goes down by factors of 2 to 1/16 and
# then of 4 to 1/2,048, one seed. The plan's arm C stays its three coefficients; these are
# reported beside it, and the best of them that is on target is the tuned baseline.
C_EXTENSION = ("C-x0.25", "C-x0.125", "C-x0.0625", "C-x0.03125", "C-x0.0078125", "C-x0.001953125",
               "C-x0.00048828125")


def c_extension_configs() -> list[dict]:
    return [config(arm, k, PILOT_SEED) for arm in C_EXTENSION for k in KS]


def followup_configs() -> list[dict]:
    """Arm C at its base coefficient with A's bandwidth, without its warm-up, or both: one seed, both k."""
    return [config(arm, k, PILOT_SEED) for arm in FOLLOWUP_ARMS for k in KS]


def smoke_configs() -> list[dict]:
    """One tiny CPU run per kind of arm, on real GPT-2 small activations."""
    k, seed = 16, 42
    arms = {"A": {}, "A-rho0": {}, "A-nocal": {}, "B": {"coefficient": 0.5}, "C-x1": {}, "C-nocal": {},
            "D-mid": {"coefficient": 0.02}, "E": {"proportional_gain": 10 * PAPER_DUAL_STEP * k},
            "TopK": {}, "BatchTopK": {}, "tc-A": {}, "tc-C-x1": {}, "tc-TopK": {}}
    out = []
    for arm, extra in arms.items():
        c = config(arm, k, seed, **extra)
        c["run"].update({"name": f"smoke-{arm}", "test": "smoke", "device": "cpu"})
        c["data"].update({"token_file": "data/tokens/openwebtext-gpt2-s42-smoke.npy",
                          "token_sha256": SMOKE_TOKEN_SHA256, "train": [0, 200],
                          "val": [200, 216], "test": [216, 256], "batch_contexts": 2})
        c["trainable"]["normalise"]["batches"] = 2
        c["optim"].update({"train_contexts": 16, "warmup_steps": 2})
        c["log"]["every_steps"] = 1
        c["eval"] = {"split": "test", "contexts": 4, "batch_contexts": 2, "spliced_loss": True}
        for term in c["objective"]["terms"]:
            if term["controller"]["kind"] == "ramp":
                term["controller"]["warmup_steps"] = 4
        if c["trainable"]["activation"]["kind"] == "batchtopk":
            c["trainable"]["activation"]["threshold_start_step"] = 0
        out.append(copy.deepcopy(c))
    return out


# Short runs that give the cost of a full one. Only the length differs from the T1 config,
# so set-up and evaluation take what they take in a real run. A and TopK go on for 20M
# tokens: a latent first counts as dead after 10M, and the auxiliary loss costs nothing before.
# BatchTopK goes past the step at which its inference threshold starts, or it cannot be evaluated.
TIMING_CONTEXTS = {"A": 20000, "TopK": 20000, "C-x1": 3200, "BatchTopK": 9600, "tc-A": 3200, "tc-TopK": 3200}


def timing_configs() -> list[dict]:
    """One cut-short run per kind of training step, for estimating GPU-hours before a launch."""
    out = []
    for arm, contexts in TIMING_CONTEXTS.items():
        c = config(arm, 16, PILOT_SEED)
        c["run"].update({"name": f"timing-{arm}", "test": "timing"})
        c["optim"]["train_contexts"] = contexts
        out.append(c)
    return out


# Not in the plan; added on 2026-11-12 after T1's first runs. At layer 8 the mean activation is
# 43% of the squared norm, the paper's code starts the decoder bias at zero, and more than half
# of the latents were dead a fifth of the way through training in every arm that had got that
# far. The supplement repeats four arms with the bias started at the data mean, one seed, to
# show whether T1's reading depends on that start.
SUPPLEMENT_ARMS = ("A", "C-x1", "TopK", "BatchTopK")


def supplement_configs() -> list[dict]:
    out = []
    for arm in SUPPLEMENT_ARMS:
        for k in KS:
            c = config(arm, k, PILOT_SEED)
            c["run"].update({"name": f"t1s-{arm}-k{k}-s{PILOT_SEED}", "test": "t1s"})
            c["trainable"]["bias_init"] = "mean"
            out.append(c)
    return out
