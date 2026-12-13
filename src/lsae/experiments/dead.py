"""The plan of 2026-11-16 (plans/archive/2026-11-16-dead-latents-and-the-warm-start-lead.md): does the warm start's lead
at k = 16 and 256 on GPT-2 small survive once BatchTopK's auxiliary loss has been tuned?

Step 2, the pilots: BatchTopK on seed 0 at both budgets under four auxiliary settings (the window after which a
silent latent counts as dead, 2M or 0.5M tokens; the coefficient, 1/32 or 1/8). The tuned setting at a budget is
the pilot with the best count-matched explained variance on the validation rows (``chosen``, from the pilots'
``read-dead.json``).

Step 3, the comparison: BatchTopK under the tuned setting on the two other seeds (seed 0 is the pilot), the warm
start under the same setting on three seeds, and the third seed at k = 256 under T1's setting for both arms.

A run under T1's setting is stage 4's config under stage 4's name; a run under another setting is named
``dl-<arm>+w<window>M+c<1/coefficient>-k<k>-s<seed>``.

The outcome (``outcome``) is read at k = 256, each arm at the better of its two settings; the plan file lists how
each phrase of the rule is read.
"""

import statistics

from lsae.experiments import controller, scale
from lsae.experiments.reading import run_key

KS = (16, 256)
DECIDING_K = 256
PILOT_SEED = 0
SEEDS = (42, 0, 1)
WINDOWS = (2_000_000, 500_000)
COEFFICIENTS = (1 / 32, 1 / 8)
GRID = tuple((window, coefficient) for window in WINDOWS for coefficient in COEFFICIENTS)
T1_SETTING = (10_000_000, 1 / 32)
ARMS = ("BatchTopK", "warm-10+bw-0.03")
HELD_OUT_CONTEXTS = 9_800   # 10.0M tokens with the first position dropped
DEAD_POINTS = 0.02          # "within 2 points"
MECHANISM_CORRELATION = 0.2


def tag(setting) -> str:
    window, coefficient = setting
    return f"w{window / 1e6:g}M+c{round(1 / coefficient)}"


def arm_name(arm: str, setting) -> str:
    return arm if tuple(setting) == T1_SETTING else f"{arm}+{tag(setting)}"


def config(arm: str, k: int, seed: int, setting=T1_SETTING) -> dict:
    c = scale.config(arm, k, seed)
    if tuple(setting) != T1_SETTING:
        name = arm_name(arm, setting)
        c["trainable"]["aux"].update({"dead_tokens": int(setting[0]), "coefficient": float(setting[1])})
        c["run"].update({"name": f"dl-{name}-k{k}-s{seed}", "arm": name, "test": "dead"})
    return c


def pilot_configs() -> list[dict]:
    return [config("BatchTopK", k, PILOT_SEED, setting) for k in KS for setting in GRID]


def third_seed_configs() -> list[dict]:
    return [config(arm, DECIDING_K, 1) for arm in ARMS]


def first_wave_configs() -> list[dict]:
    return pilot_configs() + third_seed_configs()


def chosen(reads: list[dict]) -> dict[int, tuple[int, float]]:
    """The tuned setting at each budget from the pilots' reads: the best explained variance on the validation rows."""
    out = {}
    for k in KS:
        scores = {(r["aux"]["dead_tokens"], r["aux"]["coefficient"]): r["val"]["explained_variance"]
                  for r in reads if r["k"] == k and r["run"].startswith("dl-BatchTopK+") and r["run"].endswith(f"-s{PILOT_SEED}")}
        if set(scores) != set(GRID):
            raise ValueError(f"k = {k}: {len(scores)} of the {len(GRID)} pilots have been read")
        out[k] = max(GRID, key=lambda setting: scores[setting])
    return out


def comparison_configs(tuned: dict[int, tuple[int, float]]) -> list[dict]:
    return [config(arm, k, seed, tuned[k]) for k in KS for arm in ARMS for seed in SEEDS
            if not (arm == "BatchTopK" and seed == PILOT_SEED)]


# ----------------------------------------------------------------------------------- reading


def _runs(finals: list[dict], arm: str, k: int) -> list[dict]:
    return [f for f in finals if run_key(f)[:2] == (arm, k) and f["seed"] in SEEDS]


def read_budget(finals: list[dict], tuned: dict, k: int) -> dict | None:
    """Each arm at the better of its two settings, the warm start against BatchTopK there, and the dead rates.
    None until both settings of both arms have all three seeds."""
    best, dead_rate = {}, {}
    for arm in ARMS:
        means = {}
        for name in (arm, arm_name(arm, tuned[k])):
            runs = _runs(finals, name, k)
            if {f["seed"] for f in runs} != set(SEEDS):
                return None
            means[name] = statistics.fmean(f["eval_matched"]["explained_variance"] for f in runs)
        best[arm] = max(means, key=means.get)
        dead_rate[arm] = statistics.fmean(f["eval_matched"]["dead_frac"] for f in _runs(finals, best[arm], k))
    batchtopk, warm = ARMS
    lead = controller.against(finals, best[warm], best[batchtopk], k, SEEDS)
    reference = next((f for f in _runs(finals, batchtopk, k) if f["seed"] == PILOT_SEED), None)
    pilots = [f for setting in GRID for f in _runs(finals, arm_name(batchtopk, setting), k) if f["seed"] == PILOT_SEED]
    halved = None
    if reference is not None and len(pilots) == len(GRID):
        halved = any(f["eval_matched"]["dead_frac"] < 0.5 * reference["eval_matched"]["dead_frac"] for f in pilots)
    return {"best": best, "dead": dead_rate, "lead": lead, "halved": halved,
            "dead_matched": dead_rate[batchtopk] - dead_rate[warm] <= DEAD_POINTS}


def outcome(finals: list[dict], tuned: dict, mechanism: bool | None, k: int = DECIDING_K) -> str | None:
    """The row of the plan's table the results fall in; None until every run is in. ``mechanism``: whether read 3
    showed rare latents at lower thresholds (None if it was not read)."""
    cell = read_budget(finals, tuned, k)
    if cell is None or cell["halved"] is None:
        return None
    lead = cell["lead"]["lead"]
    if cell["dead_matched"]:
        return "own reason" if lead else "untuned baseline"
    if lead and not cell["halved"] and mechanism:
        return "keeps latents alive"
    return "unresolved"
