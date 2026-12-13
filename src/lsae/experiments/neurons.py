"""The plan of 2026-11-17 (plans/archive/2026-11-17-icml-neuron-basis.md): learned thresholds on the model's own neurons
against stronger baselines, at higher shares and on a larger model. Gates 1 and 3 are here; gate 2's ablations are
in ``neuron_ablations``.

Settings and the learned arm are T3's (``lsae.experiments.t3``). Runs are named ``<test>-<arm>-K<K>-s<seed>`` with
test ``ng`` (GPT-2 small), ``nq`` (Qwen2.5-0.5B) or ``nq15`` (Qwen2.5-1.5B). ``QWEN15`` reads the token file of
Qwen2.5-0.5B (the tokenizers agree: ``scripts/check_tokenizers.py``) and takes 4 contexts a step, as 8 do not fit a
24 GB card (gate 0's pilot); T3's 5,000 steps are kept.

Every arm is scored twice: as it ran, and with its count matched to K (a threshold arm's common scale solved on
the first validation rows; ``eval_matched``). The rule reads ``eval_matched``.

The learned mask at T3's three budgets is T3's own run, scored again here at a matched count by a run of zero
steps that starts from its checkpoint (``M-dual`` with ``run.init_from``). New learned runs log every step, score
their validation rows at 90% and 100% of training, and keep the mean of each threshold over the last 5% of steps.

Arm sets (section 2 of the plan): ``UNTRAINED`` compete for "the best competing arm"; ``REFERENCES`` and
``MODIFYING`` are reported only.
"""

import copy
import dataclasses
import math
import re
import statistics

from lsae.experiments import t3

STEP_SIZE, PROPORTIONAL_GAIN, LR = 0.1, 1.0, 0.1  # what T3's pilots chose, on both of its models
SHARES = (0.02, 0.05, 0.10, 0.30, 0.50)
SEEDS = t3.SEEDS
LEAD, FAIL = 0.30, 0.15
ON_TARGET = 0.01  # a cell is read only if its test count is within 1% of K
AVERAGE_SHARE = 0.05
CORRECTION_RATES = (1e-4, 1e-3)
CORRECTION_SHARES = (0.05, 0.30)
GREEDY_MOVES = {"topk-greedy-m5": 0.05, "topk-greedy-m10": 0.10}

GPT2 = dataclasses.replace(t3.GPT2, test="ng", eval_contexts=1000)
QWEN = dataclasses.replace(t3.QWEN, test="nq", eval_contexts=2000)
QWEN15 = dataclasses.replace(t3.QWEN, test="nq15", model="Qwen/Qwen2.5-1.5B", n_layers=28, n_neurons=8960,
                             budgets=(12544, 75264),  # 448 and 2,688 neurons a layer: 5% and 30% of 250,880
                             train_contexts=20000,    # 5,000 steps of 4 contexts of 256 tokens
                             pilot_contexts=4000, eval_contexts=2000, pilot_eval_contexts=96)
# the plan of 25 Nov (plans/archive/2026-11-25-qwen3.md): 1%, 5%, 10% and 30% of each model's neurons, multiples of 28. Both
# read Qwen2.5's token file (the Qwen3 tokenizers encode it identically: scripts/check_tokenizers.py, 25 Nov)
QWEN3_06 = dataclasses.replace(t3.QWEN, test="nq06", model="Qwen/Qwen3-0.6B", n_layers=28, n_neurons=3072,
                               budgets=(868, 4312, 8596, 25816), eval_contexts=2000)
QWEN3_17 = dataclasses.replace(t3.QWEN, test="nq17", model="Qwen/Qwen3-1.7B", n_layers=28, n_neurons=6144,
                               budgets=(1708, 8596, 17192, 51604),
                               train_contexts=20000,    # 5,000 steps of 4 contexts of 256 tokens, as Qwen2.5-1.5B
                               pilot_contexts=4000, eval_contexts=2000, pilot_eval_contexts=96)
# the co-author's cluster (30 Nov): 80 GB cards. Qwen3-8B in full precision, 2 contexts a batch; Qwen3-14B with the
# frozen model in half precision (LSAE_MODEL_DTYPE=bfloat16), 1 context a batch
QWEN3_8 = dataclasses.replace(QWEN3_17, test="nq8", model="Qwen/Qwen3-8B", n_layers=36, n_neurons=12288, budgets=(2304, 4608))
QWEN3_14 = dataclasses.replace(QWEN3_17, test="nq14", model="Qwen/Qwen3-14B", n_layers=40, n_neurons=17408, budgets=(2560, 5120))
SETTINGS = {"ng": GPT2, "t3": GPT2, "nq": QWEN, "t3q": QWEN, "nq15": QWEN15, "ngl": GPT2, "nql": QWEN, "nq15l": QWEN15,
            "nq06": QWEN3_06, "nq17": QWEN3_17, "nq8": QWEN3_8, "nq14": QWEN3_14}
LONG = {"ng": "ngl", "nq": "nql", "nq15": "nq15l"}  # runs of a cell the convergence rule doubled
CONTEXTS_A_STEP = {"ng": 8, "nq": 8, "nq15": 4, "nq06": 8, "nq17": 2, "nq8": 2, "nq14": 1}   # contexts in one batch
# Qwen3-1.7B: a step of 4 contexts fits a 24 GB card for the mask alone (20.8 GB) but not with the trained correction
# (timing run of 26 Nov), so every run of it takes batches of 2 and a trained run adds two batches' gradients a step
ACCUMULATE = {"nq17": 2, "nq8": 2, "nq14": 4}
SOLVE_CONTEXTS = {"ng": 100, "nq": 400, "nq15": 400, "nq06": 400, "nq17": 400, "nq8": 400, "nq14": 400}
MODELS = {"gpt2": GPT2, "qwen": QWEN, "qwen15": QWEN15, "qwen3-06": QWEN3_06, "qwen3-17": QWEN3_17}
FIXED_BUDGETS = ("nq15", "nq06", "nq17", "nq8", "nq14")   # settings whose budgets are listed, not SHARES of their neurons

UNTRAINED = ("topk-uniform", "topk-pooled", "topk-contrib", "topk-pooled-contrib", "M-pct", "L-pct", "topk-realloc",
             "topk-greedy")
STATIC_UNTRAINED = ("topk-uniform", "topk-pooled", "topk-contrib", "topk-pooled-contrib", "M-pct", "L-pct")
REFERENCES = ("attribution", "topk-random", "topk-inverse")
# ``+rcorr``: the correction of Shabalin and Piotrowski (identity-started map on the masked output, skip from the
# input, bias); ``+corr``: the skip term alone, the first form built, kept as a labelled ablation (seed 42 pilots)
MODIFYING = ("topk-uniform+rcorr", "M-dual+rcorr", "topk-uniform+corr")
LEARNED = "M-dual"
JOINT = "M-dual+rcorr-joint"
SCALE_JOINT, SCALE_TOPK = "M-dual+scale-joint", "topk-uniform+scale"   # item 3 of 25 Nov: offset + one scalar a layer


def budget(setting: t3.Setting, share: float) -> int:
    """K for a share of all MLP neurons: the nearest multiple of the number of layers."""
    return round(share * setting.n_layers * setting.n_neurons / setting.n_layers) * setting.n_layers


def budgets(setting: t3.Setting) -> list[int]:
    return list(setting.budgets) if setting.test in FIXED_BUDGETS else [budget(setting, share) for share in SHARES]


def steps(setting: t3.Setting) -> int:
    return setting.train_contexts // (CONTEXTS_A_STEP[setting.test] * ACCUMULATE.get(setting.test, 1))


# ----------------------------------------------------------------------------------- configs


def _finish(c: dict, setting: t3.Setting, arm: str, k: int, seed: int, long: bool = False) -> dict:
    contexts = CONTEXTS_A_STEP[setting.test]
    test = LONG[setting.test] if long else setting.test
    c["run"].update({"name": f"{test}-{arm}-K{k}-s{seed}", "test": test, "arm": arm})
    c["data"]["batch_contexts"] = contexts
    split = c["eval"]["split"]
    scored = setting.eval_contexts if split == "test" else setting.val[1] - setting.val[0]
    c["eval"].update({"contexts": scored, "batch_contexts": contexts,
                      "matched": {"target_l0": float(k), "split": "val", "contexts": SOLVE_CONTEXTS[setting.test],
                                  "tolerance": 0.001}})
    if contexts < 8:
        c["trainable"]["calibration_batches"] = 128 // contexts  # the 16 batches of 8 contexts the smaller models calibrate on
    if setting.test in ACCUMULATE and c["optim"].get("train_contexts", 0) > 0:
        c["optim"]["accumulate"] = ACCUMULATE[setting.test]
    return c


def _learned(c: dict, setting: t3.Setting, k: int) -> dict:
    c["optim"].update({"lr": LR, "train_contexts": setting.train_contexts})
    c["objective"]["terms"] = [{
        "count": "active", "target": float(k), "sense": "upper", "penalty": {"kind": "hinge", "rho": 0.0},
        "controller": {"kind": "pi", "step_size": STEP_SIZE, "proportional_gain": PROPORTIONAL_GAIN, "initial": 0.0}}]
    c["log"].update({"every_steps": 1, "validate_at": [0.9, 1.0]})
    n = steps(setting)
    c["trainable"]["mask"]["average_from_step"] = n - round(AVERAGE_SHARE * n)
    return c


def config(arm: str, setting: t3.Setting, k: int, seed: int, *, per_layer: list[int] | None = None,
           lr: float | None = None, start: str | None = None, coefficient: float | None = None, long: bool = False) -> dict:
    """One run of the plan. ``per_layer``: topk-realloc's allocation. ``lr``: a pilot's or the chosen rate of a
    correction or a static mask. ``start``: the run whose mask a zero-step rescoring or a correction starts from.
    ``coefficient``: a fixed coefficient per active neuron. ``long``: twice the steps, for a cell the convergence
    rule doubled (the learned arm is then trained afresh, not T3's run scored again)."""
    if long:
        setting = dataclasses.replace(setting, train_contexts=2 * setting.train_contexts)
        if arm == LEARNED:
            start = None
    layers = setting.n_layers
    if arm in ("topk-uniform", "topk-pooled", "topk-contrib", "topk-pooled-contrib", "M-pct", "topk-realloc",
               "topk-uniform-zero"):
        c = t3.config(arm, k, seed, per_layer=per_layer, setting=setting)
    else:
        c = t3.config("M-pct", k, seed, setting=setting)  # T3's mask settings, nothing trained
        mask = c["trainable"]["mask"]
        if arm == "L-pct":
            mask["per"] = "layer"
        elif arm == "topk-uniform-abs":  # uniform top-k ranked by |activation|, dropped neurons still at their mean
            c["trainable"]["mask"] = {"kind": "topk_layer", "k": [k // layers] * layers, "score": "absolute"}
        elif arm in ("topk-random", "topk-inverse"):
            c["trainable"]["mask"] = {"kind": "topk_layer", "k": [k // layers] * layers, "score": arm.split("-")[1]}
            if arm == "topk-random":
                c["trainable"]["mask"]["seed"] = seed
        elif arm == "attribution":
            c["trainable"]["mask"] = {"kind": "topk_pooled", "k": k, "score": "attribution"}
        elif arm in GREEDY_MOVES or arm == "topk-greedy":
            if arm == "topk-greedy" and lr is None:
                raise ValueError("topk-greedy needs the chosen move share, passed as lr")
            share = GREEDY_MOVES.get(arm, lr)
            c["trainable"]["mask"] = {"kind": "topk_greedy", "k": k, "move_share": share, "greedy_batches": 3 * layers}
            if arm in GREEDY_MOVES:  # a pilot: scored on the validation rows, which choose the move
                c["eval"]["split"] = "val"
        elif arm in (LEARNED, "M-dual-check", "M-layer", "M-dual-zero"):
            if arm == LEARNED and start is not None:  # T3's own run, scored again from its checkpoint
                c["run"]["init_from"] = f"starts/{start}"
            else:
                _learned(c, setting, k)
                if arm == "M-layer":
                    mask["per"] = "layer"
                if arm == "M-dual-zero":
                    c["trainable"]["off_value"] = "zero"
        elif arm == "M-dual-perlayer":
            _learned(c, setting, k)
            term = c["objective"]["terms"][0]
            c["objective"]["terms"] = [{**copy.deepcopy(term), "count": f"active_l{layer}", "target": float(k // layers)}
                                       for layer in range(layers)]
        elif arm.startswith("M-fixed-"):
            if coefficient is None:
                raise ValueError(f"{arm} needs a coefficient")
            _learned(c, setting, k)
            c["objective"]["terms"] = [{"count": "active", "target": float(k), "sense": "upper", "penalty": {"kind": "linear"},
                                        "controller": {"kind": "fixed", "value": float(coefficient)}}]
        elif arm.startswith("HC-static"):
            if lr is None:
                raise ValueError(f"{arm} needs a learning rate")
            _learned(c, setting, k)
            # the published recipe (source check of 17 Nov): every gate open at the start, the count's target moved
            # linearly from all neurons to K over the first 80% of steps
            c["trainable"]["mask"] = {"kind": "hard_concrete", "initial_active": float(k), "initial_log_alpha": 10.0}
            c["objective"]["terms"][0]["target_warmup"] = {"start": float(layers * setting.n_neurons),
                                                           "steps": round(0.8 * steps(setting))}
            c["optim"]["lr"] = float(lr)
        elif arm == JOINT:  # the joint test of 19 Nov: thresholds and the published correction trained together
            if lr is None:
                raise ValueError(f"{arm} needs the correction's rate")
            _learned(c, setting, k)
            c["trainable"].update({"correction": "recon_skip", "train": "both", "correction_lr": float(lr)})
        elif arm == SCALE_JOINT:  # plan of 25 Nov, item 3: thresholds trained jointly with an offset and a scalar a layer
            if lr is None:
                raise ValueError(f"{arm} needs the add-on's rate")
            _learned(c, setting, k)
            c["trainable"].update({"correction": "scale", "train": "both", "correction_lr": float(lr)})
        elif arm.startswith(("topk-uniform+corr", "topk-uniform+rcorr", "topk-uniform+remix", "topk-uniform+scale")) or arm in ("M-dual+corr", "M-dual+rcorr"):
            if lr is None:
                raise ValueError(f"{arm} needs a learning rate")
            if arm.startswith("M-dual"):
                if start is None:
                    raise ValueError(f"{arm} needs the learned run it starts from")
                c["run"]["init_from"] = f"starts/{start}"
            else:
                c["trainable"]["mask"] = {"kind": "topk_layer", "k": [k // layers] * layers}
            form = "recon_skip" if "+rcorr" in arm else "recon" if "+remix" in arm else "scale" if "+scale" in arm else "linear"
            c["trainable"].update({"correction": form, "train": "correction"})
            c["optim"].update({"lr": float(lr), "train_contexts": setting.train_contexts})
            c["log"].update({"every_steps": 1, "validate_at": [0.9, 1.0]})
        else:
            raise ValueError(f"unknown arm {arm!r}")
    if c["optim"]["train_contexts"] > setting.train[1] - setting.train[0]:
        c["optim"]["repeat"] = True  # a doubled Qwen cell: a second pass over the 40,000 training contexts
    return _finish(c, setting, arm, k, seed, long)


def rate_tag(lr: float) -> str:
    return f"lr{lr:g}"


OLD = {"ng": "t3", "nq": "t3q"}  # the T3 test whose runs this plan scores again


def gate1_static_configs(realloc: dict[tuple[str, int, int], list[int]]) -> list[dict]:
    """Gate 1's runs that need no result of this plan: the learned mask at 30% and 50%, T3's learned runs scored
    again, the convergence check, every untrained arm and reference at five budgets, the greedy and correction
    pilots, and re-allocated top-k at T3's budgets with T3's own allocations (``realloc``: (T3 test, K, seed) to the
    per-layer k of T3's ``topk-realloc`` run)."""
    out = []
    for setting in (GPT2, QWEN):
        old = OLD[setting.test]
        for k in budgets(setting):
            for seed in SEEDS:
                out += [config(arm, setting, k, seed) for arm in STATIC_UNTRAINED + REFERENCES]
                if k not in setting.budgets:
                    out.append(config(LEARNED, setting, k, seed))
                else:
                    out.append(config(LEARNED, setting, k, seed, start=f"{old}-M-dual-K{k}-s{seed}"))
                    out.append(config("topk-realloc", setting, k, seed, per_layer=realloc[old, k, seed]))
            out += [config(arm, setting, k, SEEDS[0]) for arm in GREEDY_MOVES]
        out.append(config("M-dual-check", setting, budget(setting, 0.05), SEEDS[0]))
        for share in CORRECTION_SHARES:
            out += [config(f"{name}-{rate_tag(lr)}", setting, budget(setting, share), SEEDS[0], lr=lr)
                    for name in ("topk-uniform+corr", "topk-uniform+rcorr") for lr in CORRECTION_RATES]
    return out


def chosen_rate(finals: list[dict], test: str, k: int, prefix: str, rates) -> float | None:
    """The pilot rate with the lowest validation KL at the end of training; None until every pilot is in."""
    scores = {}
    for lr in rates:
        f = next((f for f in finals if f["run"] == f"{test}-{prefix}-{rate_tag(lr)}-K{k}-s{SEEDS[0]}"), None)
        if f is None or not f.get("validation"):
            return None
        scores[lr] = f["validation"][-1]["kl"]
    return min(scores, key=scores.get)


def chosen_move(finals: list[dict], test: str, k: int) -> float | None:
    """The greedy move share whose pilot has the lower KL on the validation rows at a matched count."""
    scores = {}
    for arm, share in GREEDY_MOVES.items():
        f = next((f for f in finals if f["run"] == f"{test}-{arm}-K{k}-s{SEEDS[0]}"), None)
        if f is None:
            return None
        scores[share] = f["eval_matched"]["kl"]
    return min(scores, key=scores.get)


def gate1_derived_configs(finals: list[dict]) -> list[dict]:
    """What needs this plan's own runs: re-allocated top-k at 30% and 50% from the new learned runs, the greedy
    allocation at its chosen move on three seeds, and both corrections at the chosen rate on three seeds."""
    out = []
    for setting in (GPT2, QWEN):
        for k in budgets(setting):
            for seed in SEEDS:
                f = next((f for f in finals if f["run"] == f"{setting.test}-{LEARNED}-K{k}-s{seed}"), None)
                if f is not None and f.get("steps", 0) > 0:  # a new learned run, not T3's scored again
                    per_layer = t3.round_allocation(f["eval_matched"]["active_per_layer"], total=k)
                    out.append(config("topk-realloc", setting, k, seed, per_layer=per_layer))
            move = chosen_move(finals, setting.test, k)
            if move is not None:
                out += [config("topk-greedy", setting, k, seed, lr=move) for seed in SEEDS]
        for share in CORRECTION_SHARES:
            k = budget(setting, share)
            lr = chosen_rate(finals, setting.test, k, "topk-uniform+rcorr", CORRECTION_RATES)
            if lr is None:
                continue
            out += [config("topk-uniform+rcorr", setting, k, seed, lr=lr) for seed in SEEDS]
            for seed in SEEDS:
                start = f"{OLD[setting.test]}-M-dual-K{k}-s{seed}" if k in setting.budgets else f"{setting.test}-M-dual-K{k}-s{seed}"
                out.append(config("M-dual+rcorr", setting, k, seed, lr=lr, start=start))
    return out


# ----------------------------------------------------------------------------------- reading


_NAME = re.compile(r"(?P<test>[a-z0-9]+)-(?P<arm>.+)-K(?P<k>\d+)-s(?P<seed>\d+)")


def key(final: dict) -> tuple[str, str, int, int]:
    """(test, arm, K, seed) from a run named ``<test>-<arm>-K<K>-s<seed>``."""
    match = _NAME.fullmatch(final["run"])
    if match is None:
        raise ValueError(f"cannot read test, arm, K and seed from {final['run']!r}")
    return match["test"], match["arm"], int(match["k"]), int(match["seed"])


def _cell_finals(finals: list[dict], setting: t3.Setting, arm: str, k: int) -> dict[int, dict]:
    """The finished runs of an arm at one model and K that have a matched score, by seed; only this plan's runs
    (T3's are rescored here). Where the convergence rule doubled the cell and the arm has doubled runs, those are
    read in place of the short ones."""
    def runs(test):
        return {key(f)[3]: f for f in finals
                if "eval_matched" in f and key(f)[0] == test and key(f)[1:3] == (arm, k)}
    long = runs(LONG[setting.test]) if setting.test in LONG else {}
    return long or runs(setting.test)


def _cell(finals: list[dict], setting: t3.Setting, arm: str, k: int) -> dict[int, dict]:
    """The matched scores of an arm at one model and K, by seed (``_cell_finals``)."""
    return {seed: f["eval_matched"] for seed, f in _cell_finals(finals, setting, arm, k).items()}


def on_target(scored: dict, k: int) -> bool:
    return abs(scored["active"] - k) <= ON_TARGET * k


def lead(finals: list[dict], arm: str, competitor: str, setting: t3.Setting, k: int) -> dict | None:
    """``1 - KL(arm) / KL(competitor)`` by seed at a matched count; None unless both have every seed."""
    mine, theirs = _cell(finals, setting, arm, k), _cell(finals, setting, competitor, k)
    if not all(seed in mine and seed in theirs for seed in SEEDS):
        return None
    by_seed = [1 - mine[s]["kl"] / theirs[s]["kl"] for s in SEEDS]
    mean = statistics.fmean(by_seed)
    if not all(on_target(scored, k) for cell in (mine, theirs) for scored in cell.values()):
        standing = "off target"
    elif all(value >= LEAD for value in by_seed):
        standing = "lead"
    elif mean < FAIL:
        standing = "fail"
    else:
        standing = "unresolved"
    return {"by_seed": by_seed, "mean": mean, "standing": standing}


def mean_kl(finals: list[dict], setting: t3.Setting, arm: str, k: int) -> float | None:
    cell = _cell(finals, setting, arm, k)
    return statistics.fmean(cell[s]["kl"] for s in SEEDS) if all(s in cell for s in SEEDS) else None


def best_untrained(finals: list[dict], setting: t3.Setting, k: int, arms=UNTRAINED) -> str | None:
    """The untrained arm with the lowest mean KL at a matched count; None until every one has every seed."""
    means = {arm: mean_kl(finals, setting, arm, k) for arm in arms}
    if any(value is None for value in means.values()):
        return None
    return min(means, key=means.get)


def gate1(finals: list[dict]) -> dict:
    """Pass: a lead at three or more of the five budgets on both models. Fail: a fail at three or more on either.
    Otherwise unresolved; None until every cell can be read."""
    rows, outcome = [], None
    leads, fails, complete = {}, {}, True
    for setting in (GPT2, QWEN):
        leads[setting.test] = fails[setting.test] = 0
        for k in budgets(setting):
            best = best_untrained(finals, setting, k)
            result = lead(finals, LEARNED, best, setting, k) if best is not None else None
            rows.append({"model": setting.model, "k": k, "best": best, "lead": result})
            if result is None:
                complete = False
                continue
            leads[setting.test] += result["standing"] == "lead"
            fails[setting.test] += result["standing"] == "fail"
    if complete:
        if all(n >= 3 for n in leads.values()):
            outcome = "pass"
        elif any(n >= 3 for n in fails.values()):
            outcome = "fail"
        else:
            outcome = "unresolved"
    return {"rows": rows, "outcome": outcome}


def gate3_arms(finals: list[dict]) -> list[str]:
    """Uniform top-k and the two untrained arms with the lowest mean KL on Qwen2.5-0.5B at 5% and at 30%."""
    arms = ["topk-uniform"]
    for share in (0.05, 0.30):
        k = budget(QWEN, share)
        means = {arm: mean_kl(finals, QWEN, arm, k) for arm in UNTRAINED}
        ranked = sorted((value, arm) for arm, value in means.items() if value is not None)
        arms += [arm for _, arm in ranked[:2] if arm not in arms]
    return arms


def gate3_configs(arms: list[str], finals: list[dict]) -> list[dict]:
    out = []
    for k in QWEN15.budgets:
        for seed in SEEDS:
            out.append(config(LEARNED, QWEN15, k, seed))
            for arm in arms:
                if arm == "topk-realloc":
                    continue  # needs the learned run's allocation: derived after it
                if arm == "topk-greedy":
                    out.append(config("topk-greedy", QWEN15, k, seed, lr=chosen_move(finals, QWEN.test, budget(QWEN, 0.05)) or 0.05))
                else:
                    out.append(config(arm, QWEN15, k, seed))
        lr = chosen_rate(finals, QWEN.test, budget(QWEN, 0.05), "topk-uniform+rcorr", CORRECTION_RATES) or CORRECTION_RATES[1]
        out.append(config("topk-uniform+rcorr", QWEN15, k, SEEDS[0], lr=lr))
    return out


def gate3(finals: list[dict], arms: list[str]) -> dict:
    """Pass: a lead over the best of ``arms`` at both budgets. Fail: a fail at both. Otherwise unresolved."""
    rows = []
    for k in QWEN15.budgets:
        best = best_untrained(finals, QWEN15, k, [a for a in arms if a in UNTRAINED])
        rows.append({"model": QWEN15.model, "k": k, "best": best,
                     "lead": lead(finals, LEARNED, best, QWEN15, k) if best else None})
    standings = [row["lead"]["standing"] if row["lead"] else None for row in rows]
    outcome = None
    if None not in standings:
        outcome = "pass" if all(s == "lead" for s in standings) else "fail" if all(s == "fail" for s in standings) else "unresolved"
    return {"rows": rows, "outcome": outcome}


def kl_crossing(finals: list[dict], setting: t3.Setting, arm: str, level: float = 0.1) -> float | None:
    """The share at which an arm's mean KL first falls under ``level``, interpolated in log share; None if never."""
    points = [(k / (setting.n_layers * setting.n_neurons), mean_kl(finals, setting, arm, k)) for k in budgets(setting)]
    points = [(s, v) for s, v in points if v is not None]
    for (s0, v0), (s1, v1) in zip(points, points[1:]):
        if v0 >= level > v1:
            t = (math.log(v0) - math.log(level)) / (math.log(v0) - math.log(v1))
            return math.exp(math.log(s0) + t * (math.log(s1) - math.log(s0)))
    if points and points[0][1] < level:
        return points[0][0]
    return None


# ----------------------------------------------------------------------------------- the timing pilot


def learned(setting: t3.Setting, k: int, seed: int) -> dict:
    """T3's learned thresholds under one multiplier, with the settings T3 chose (gate 0's pilot)."""
    return t3.config("M-dual", k, seed, step_size=STEP_SIZE, proportional_gain=PROPORTIONAL_GAIN, lr=LR, setting=setting)


def timing_configs(setting: t3.Setting = QWEN15) -> list[dict]:
    out = []
    pilot = dataclasses.replace(setting, train_contexts=40000)  # as the pilot ran it, before 4 contexts were chosen
    for contexts in (8, 4):
        c = learned(pilot, setting.budgets[0], 42)
        arm = f"M-timing-b{contexts}"
        c["run"].update({"name": f"{setting.test}-{arm}-K{setting.budgets[0]}-s42", "arm": arm})
        c["data"]["batch_contexts"] = contexts
        c["optim"]["train_contexts"] = 500 * contexts
        c["eval"] = {"split": "val", "contexts": setting.pilot_eval_contexts, "batch_contexts": contexts, "spliced_loss": False}
        out.append(c)
    return out


# ----------------------------------------------------------------------------------- from runs/


def t3_realloc(runs_dir) -> dict[tuple[str, int, int], list[int]]:
    """(T3 test, K, seed) to the per-layer k T3's re-allocated top-k used, read from its run configs."""
    from pathlib import Path

    import yaml

    out = {}
    for path in sorted(Path(runs_dir).glob("t3*-topk-realloc-K*-s*/config.yaml")):
        c = yaml.safe_load(path.read_text())
        test, _, k, seed = key({"run": c["run"]["name"]})
        if (path.parent / "final.json").exists():
            out[test, k, seed] = list(c["trainable"]["mask"]["k"])
    return out


def finals_by_name(runs_dir, pattern: str = "*") -> dict[str, dict]:
    import json
    from pathlib import Path

    return {p.parent.name: json.loads(p.read_text()) for p in sorted(Path(runs_dir).glob(f"{pattern}/final.json"))}


# ----------------------------------------------------------------------------------- smoke


SMOKE_ARMS = ("M-dual", "L-pct", "topk-random", "attribution", "topk-greedy-m10", "topk-uniform+rcorr-lr0.001",
              "M-layer", "M-dual-perlayer", "HC-static-lr0.8", "M-dual-zero", "topk-uniform-zero", JOINT)


def smoke_configs() -> list[dict]:
    """Every new kind of arm on GPT-2 small for four steps of the full batch (8 contexts of 1,024 tokens), scored at a
    matched count: run on each rented GPU before any real run, so that a new arm meets full size there first."""
    from lsae.experiments.t1 import SMOKE_TOKEN_SHA256

    out = []
    for arm in SMOKE_ARMS:
        lr = 0.8 if arm.startswith("HC") else 1e-3 if "corr" in arm else None
        c = config(arm, GPT2, 1848, 42, lr=lr)
        c["run"].update({"name": f"smoke-{arm}", "test": "smoke"})
        c["data"].update({"token_file": "data/tokens/openwebtext-gpt2-s42-smoke.npy", "token_sha256": SMOKE_TOKEN_SHA256,
                          "train": [0, 200], "val": [200, 216], "test": [216, 256]})
        c["trainable"]["calibration_batches"] = 2
        if c["optim"]["train_contexts"]:
            c["optim"].update({"train_contexts": 32, "warmup_steps": 2})
        mask = c["trainable"]["mask"]
        if mask.get("average_from_step") is not None:
            mask["average_from_step"] = 2
        if mask["kind"] == "topk_greedy":
            mask.update({"greedy_batches": 2, "max_iterations": 2})
        c["eval"].update({"split": "test", "contexts": 16})
        c["eval"]["matched"]["contexts"] = 16
        out.append(c)
    return out


# ----------------------------------------------------------------------------------- cost

SECONDS_A_STEP = {"gpt2": 889 / 2500, "Qwen/Qwen2.5-0.5B": 1517 / 5000, "Qwen/Qwen2.5-1.5B": 176 / 500,  # T3's and gate 0's runs
                  "Qwen/Qwen3-0.6B": 0.48, "Qwen/Qwen3-1.7B": 0.36}   # the timing run of 26 Nov (100 steps, warm-up included); Qwen3-1.7B a batch of 2, two a step
SCORING_SECONDS = {"gpt2": 150, "Qwen/Qwen2.5-0.5B": 200, "Qwen/Qwen2.5-1.5B": 400,  # load, calibrate, score twice (a guess)
                   "Qwen/Qwen3-0.6B": 300, "Qwen/Qwen3-1.7B": 600}
GREEDY_SECONDS = {"gpt2": 240, "Qwen/Qwen2.5-0.5B": 480, "Qwen/Qwen2.5-1.5B": 900}  # a guess


def run_hours(cfg) -> float:
    """An estimate of one mask run's GPU-hours, from T3's and gate 0's measured seconds a step."""
    model = cfg.model.name
    seconds = SCORING_SECONDS[model] + cfg.n_steps * cfg.optim.accumulate * SECONDS_A_STEP[model]
    if cfg.trainable.mask.kind == "topk_greedy":
        seconds += GREEDY_SECONDS[model]
    seconds += len(cfg.log.validate_at) * SCORING_SECONDS[model] / 3
    return seconds / 3600



# ----------------------------------------------------------------------------------- the convergence rule

CONVERGED = 0.01  # the validation KL may move this much, relatively, between 90% and 100% of training


def doubled_cells(finals: list[dict]) -> set[tuple[str, int]]:
    """Cells (test, K) whose learned runs' validation KL moved by more than 1%, as a mean over the runs read, between
    90% and 100% of training: their trained arms run again with twice the steps."""
    changes: dict = {}
    for f in finals:
        v = f.get("validation")
        test, arm, k, _ = key(f)
        if arm in (LEARNED, "M-dual-check") and v and len(v) > 1:
            changes.setdefault((test, k), []).append(v[-1]["kl"] / v[0]["kl"] - 1)
    return {cell for cell, values in changes.items() if abs(statistics.fmean(values)) > CONVERGED}


def doubled_configs(finals: list[dict], cells: set[tuple[str, int]]) -> list[dict]:
    """Every trained arm of a doubled cell, with twice the steps: the learned mask, the published correction on top-k
    and on the learned mask (which starts from the doubled learned run), and gate 2's trained ablations at that K."""
    from lsae.experiments import neuron_ablations

    out = []
    for test, k in sorted(cells):
        setting = SETTINGS[test]
        for seed in SEEDS:
            out.append(config(LEARNED, setting, k, seed, long=True))
            share = round(k / (setting.n_layers * setting.n_neurons), 2)
            lr = chosen_rate(finals, test, k, "topk-uniform+rcorr", CORRECTION_RATES)
            if share in CORRECTION_SHARES and lr is not None:
                out.append(config("topk-uniform+rcorr", setting, k, seed, lr=lr, long=True))
                out.append(config("M-dual+rcorr", setting, k, seed, lr=lr, start=f"{LONG[test]}-M-dual-K{k}-s{seed}", long=True))
            if test == "ng" and k in neuron_ablations.KS:
                out += [config(arm, setting, k, seed, long=True) for arm in ("M-layer", "M-dual-perlayer", "M-dual-zero")]
                hc = chosen_rate(finals, test, neuron_ablations.KS[0], "HC-static", neuron_ablations.HC_RATES)
                if hc is not None:
                    out.append(config("HC-static", setting, k, seed, lr=hc, long=True))
    return out


def doubled_realloc_configs(finals: list[dict], cells: set[tuple[str, int]]) -> list[dict]:
    """Re-allocated top-k in a doubled cell, from the doubled learned runs' allocations (scored, not trained)."""
    out = []
    for test, k in sorted(cells):
        for seed in SEEDS:
            f = next((f for f in finals if f["run"] == f"{LONG[test]}-{LEARNED}-K{k}-s{seed}"), None)
            if f is not None:
                per_layer = t3.round_allocation(f["eval_matched"]["active_per_layer"], total=k)
                c = config("topk-realloc", SETTINGS[test], k, seed, per_layer=per_layer)
                c["run"].update({"name": f"{LONG[test]}-topk-realloc-K{k}-s{seed}", "test": LONG[test]})
                out.append(c)
    return out


def doubled_gate3_configs(finals: list[dict], cells: set[tuple[str, int]]) -> list[dict]:
    """Gate 3's doubled cells: the learned mask on three seeds and the correction on seed 42 (at the rate chosen on
    Qwen2.5-0.5B at the same share), with twice the steps. The untrained arms are not trained and are not rerun."""
    out = []
    for test, k in sorted(cells):
        share = round(k / (QWEN15.n_layers * QWEN15.n_neurons), 2)
        out += [config(LEARNED, QWEN15, k, seed, long=True) for seed in SEEDS]
        lr = chosen_rate(finals, QWEN.test, budget(QWEN, share), "topk-uniform+rcorr", CORRECTION_RATES) or CORRECTION_RATES[1]
        out.append(config("topk-uniform+rcorr", QWEN15, k, SEEDS[0], lr=lr, long=True))
    return out


# ----------------------------------------------------------------------------------- the drift check of 19 Nov

DRIFT_K = 35016  # Qwen2.5-0.5B at 30%, where the learned mask's training KL rises after warm-up in every seed


def drift_configs() -> list[dict]:
    """The learned mask at Qwen2.5-0.5B 30%, seed 42, each with one setting changed: a lower rate (0.01, 0.03), a
    narrower kernel (0.05), or a tenth of the steps (500, with the same warm-up and the average over the last 5%)."""
    out = []
    for tag, change in (("lr0.01", {"optim.lr": 0.01}), ("lr0.03", {"optim.lr": 0.03}),
                        ("bw0.05", {"trainable.mask.bandwidth": 0.05}), ("short", {"steps": steps(QWEN) // 10})):
        c = config(LEARNED, QWEN, DRIFT_K, SEEDS[0])
        arm = f"{LEARNED}-{tag}"
        c["run"].update({"name": f"{QWEN.test}-{arm}-K{DRIFT_K}-s{SEEDS[0]}", "arm": arm})
        for key, value in change.items():
            if key == "steps":
                c["optim"]["train_contexts"] = value * c["data"]["batch_contexts"]
                c["trainable"]["mask"]["average_from_step"] = value - round(AVERAGE_SHARE * value)
            else:
                *path, last = key.split(".")
                d = c
                for part in path:
                    d = d[part]
                d[last] = value
        out.append(c)
    return out


# ----------------------------------------------------------------------------------- the joint correction test of 19 Nov

# (model, K, doubled): GPT-2 5% and 30%, Qwen2.5-0.5B 5% and 30%, doubled where the convergence rule doubled the cell
JOINT_CELLS = (("gpt2", 1848, True), ("gpt2", 11064, False), ("qwen", 5832, False), ("qwen", 35016, True))
JOINT_COMPETITOR = "topk-uniform+rcorr"
JOINT_BEATS = 0.15


def joint_configs(finals: list[dict]) -> list[dict]:
    """The joint arm in each cell at the correction rate top-k with the correction was given there (its pilots'
    choice), with that cell's steps; nothing until every cell's rate is known."""
    out = []
    for model, k, long in JOINT_CELLS:
        setting = MODELS[model]
        lr = chosen_rate(finals, setting.test, k, JOINT_COMPETITOR, CORRECTION_RATES)
        if lr is None:
            return []
        out += [config(JOINT, setting, k, seed, lr=lr, long=long) for seed in SEEDS]
    return out


def joint_reading(finals: list[dict]) -> dict:
    """Each cell: "leads" (KL at least 30% lower than top-k with the correction in every seed), "beats" (lower in
    every seed and at least 15% lower on average), else "neither"; "off target" if a count is more than 1% from K.
    ``method``: the correction becomes part of the method if the joint arm beats at 5% on both models; None until
    every run is in."""
    cells, complete = {}, True
    for model, k, _ in JOINT_CELLS:
        setting = MODELS[model]
        mine, theirs = _cell(finals, setting, JOINT, k), _cell(finals, setting, JOINT_COMPETITOR, k)
        if not all(seed in mine and seed in theirs for seed in SEEDS):
            complete = False
            continue
        by_seed = [1 - mine[s]["kl"] / theirs[s]["kl"] for s in SEEDS]
        mean = statistics.fmean(by_seed)
        if not all(on_target(scored, k) for cell in (mine, theirs) for scored in cell.values()):
            standing = "off target"
        elif all(value >= LEAD for value in by_seed):
            standing = "leads"
        elif all(value > 0 for value in by_seed) and mean >= JOINT_BEATS:
            standing = "beats"
        else:
            standing = "neither"
        cells[(model, k)] = {"by_seed": by_seed, "mean": mean, "standing": standing}
    low = [(model, k) for model, k, _ in JOINT_CELLS if k in (budget(MODELS[model], 0.05),)]
    method = None if not complete else all(cells[c]["standing"] in ("leads", "beats") for c in low)
    return {"cells": cells, "method": method}


# ----------------------------------------------------------------------------------- the diagnosis (plan of 2026-11-20)

SNAPSHOTS_0 = [i / 20 for i in range(21)]   # step 0: 21 snapshots, before the first step to the end
SNAPSHOTS_2 = [i / 10 for i in range(11)]


def _renamed(c: dict, arm: str, k: int) -> dict:
    c["run"].update({"name": f"{c['run']['test']}-{arm}-K{k}-s{c['run']['seed']}", "arm": arm})
    return c


def diagnosis_configs(step: int | str, final_multiplier: float | None = None) -> list[dict]:
    """Step 0: the drifting cell (Qwen2.5-0.5B 30%) and two healthy ones (GPT-2 30%, Qwen2.5-0.5B 5%), seed 42, each
    gate 1's learned run again with 21 snapshots. Step 2: the drifting cell with one suspect removed per run (four
    times the batch by accumulation; the multiplier frozen at gate 1's final value, ``final_multiplier``; one budget
    per layer; a kernel of 0.4), top-k with the correction again with its validation KL at 20 points, and rate 0.01
    for four times the steps; 11 snapshots each."""
    seed = SEEDS[0]
    if step == "check":  # the diagnosis at full size before the real runs: the drifting cell for 40 steps
        c = _renamed(config(LEARNED, QWEN, DRIFT_K, seed), f"{LEARNED}-snapcheck", DRIFT_K)
        c["optim"].update({"train_contexts": 40 * CONTEXTS_A_STEP[QWEN.test], "warmup_steps": 10})
        c["trainable"]["mask"]["average_from_step"] = 38
        c["log"].update({"snapshot_at": [0.0, 0.5, 1.0], "validate_at": [1.0]})
        return [c]
    if step == 0:
        out = []
        for setting, k in ((QWEN, DRIFT_K), (GPT2, budget(GPT2, 0.30)), (QWEN, budget(QWEN, 0.05))):
            c = _renamed(config(LEARNED, setting, k, seed), f"{LEARNED}-snap", k)
            c["log"]["snapshot_at"] = list(SNAPSHOTS_0)
            out.append(c)
        return out
    if final_multiplier is None:
        raise ValueError("step 2 needs gate 1's final multiplier at the drifting cell")
    k, n = DRIFT_K, steps(QWEN)
    acc = _renamed(config(LEARNED, QWEN, k, seed), f"{LEARNED}-acc4", k)
    acc["optim"].update({"accumulate": 4, "train_contexts": 4 * QWEN.train_contexts, "repeat": True})
    frozen = _renamed(config(LEARNED, QWEN, k, seed), f"{LEARNED}-frozen", k)
    frozen["objective"]["terms"][0]["controller"] = {"kind": "fixed", "value": float(final_multiplier)}
    perlayer = _renamed(config("M-dual-perlayer", QWEN, k, seed), "M-dual-perlayer-snap", k)
    wide = _renamed(config(LEARNED, QWEN, k, seed), f"{LEARNED}-bw0.4", k)
    wide["trainable"]["mask"]["bandwidth"] = 0.4
    long = _renamed(config(LEARNED, QWEN, k, seed), f"{LEARNED}-lr0.01-long", k)
    long["optim"].update({"lr": 0.01, "train_contexts": 4 * QWEN.train_contexts, "repeat": True})
    long["trainable"]["mask"]["average_from_step"] = 4 * n - round(AVERAGE_SHARE * 4 * n)
    out = [acc, frozen, perlayer, wide, long]
    for c in out:
        c["log"]["snapshot_at"] = list(SNAPSHOTS_2)
    corr = config("topk-uniform+rcorr", QWEN, k, seed, lr=1e-4)
    corr = _renamed(corr, "topk-uniform+rcorr-curve", k)
    corr["log"]["validate_at"] = [i / 20 for i in range(1, 21)]
    return out + [corr]


# ----------------------------------------------------------------------------------- the rate follow-up of 21 Nov

SLOW = "M-dual-lr0.01"
SLOW_RATE = 0.01
RATE_CELLS = (("nq", 5832), ("nq", 35016), ("nq", 58368), ("nq15", 12544), ("nq15", 75264))
HIGH_SHARE_CELLS = (("nq", 35016), ("nq", 58368), ("nq15", 75264))


REMAINING_CELLS = (("ng", 732), ("ng", 1848), ("ng", 3684), ("ng", 11064), ("ng", 18432), ("nq", 2328), ("nq", 11664))


def rate_configs(cells=RATE_CELLS, momentum: bool = True) -> list[dict]:
    """The learned mask at rate 0.01 in the five Qwen cells, three seeds (Qwen2.5-0.5B 30% seed 42 ran in the drift
    check); and Qwen2.5-0.5B 30% seed 42 at rate 0.1 with Adam's first moment at 0.99, with 11 snapshots."""
    out = []
    for test, k in cells:
        for seed in SEEDS:
            if (test, k, seed) == ("nq", DRIFT_K, SEEDS[0]):
                continue
            c = _renamed(config(LEARNED, SETTINGS[test], k, seed), SLOW, k)
            c["optim"]["lr"] = SLOW_RATE
            out.append(c)
    if not momentum:
        return out
    run = _renamed(config(LEARNED, QWEN, DRIFT_K, SEEDS[0]), f"{LEARNED}-b0.99", DRIFT_K)
    run["optim"]["betas"] = [0.99, 0.999]
    run["log"]["snapshot_at"] = list(SNAPSHOTS_2)
    return out + [run]


def rate_reading(finals: list[dict], cells=RATE_CELLS) -> dict:
    """Each cell: the rate (0.1, the runs gate 1 or 3 read, doubled where doubled; or 0.01) whose learned runs have
    the lower mean KL at K on the validation rows, read against the best untrained arm with gate 1's standing.
    ``cost_at_rate_0_01``: rate 0.01's mean test KL over rate 0.1's, less one. ``high_shares``: whether the chosen
    rate leads at Qwen2.5-0.5B 30% and 50% and Qwen2.5-1.5B 30%; None until every cell is in."""
    wanted, cells, complete = cells, {}, True
    for test, k in wanted:
        setting = SETTINGS[test]
        runs = {rate: _cell_finals(finals, setting, arm, k) for rate, arm in ((0.1, LEARNED), (SLOW_RATE, SLOW))}
        if not all(all(seed in r and "validation_matched" in r[seed] for seed in SEEDS) for r in runs.values()):
            complete = False
            continue
        validation = {rate: statistics.fmean(r[s]["validation_matched"]["kl"] for s in SEEDS) for rate, r in runs.items()}
        rate = min(validation, key=validation.get)
        arm = LEARNED if rate == 0.1 else SLOW
        present = [a for a in UNTRAINED if mean_kl(finals, setting, a, k) is not None]
        best = best_untrained(finals, setting, k, present)
        result = lead(finals, arm, best, setting, k)
        cells[(test, k)] = {"rate": rate, "validation": validation, "best_untrained": best, "lead": result,
                            "standing": result["standing"] if result else None,
                            "cost_at_rate_0_01": mean_kl(finals, setting, SLOW, k) / mean_kl(finals, setting, LEARNED, k) - 1}
    high = None if not complete else all(cells[c]["standing"] == "lead" for c in HIGH_SHARE_CELLS if c in cells)
    return {"cells": cells, "high_shares": high}


# ----------------------------------------------------------------------------------- the fair correction test of 23 Nov

FAIR_GRID = (1e-5, 1e-4, 1e-3)
JOINT_SLOW = f"{JOINT}-t0.01"      # the joint arm with the thresholds at rate 0.01
TUNED = f"{JOINT_COMPETITOR}-tuned"  # top-k with the correction at a rate other than gate 1's


def _joint_slow(seed: int, rate: float, long: bool, arm: str) -> dict:
    c = config(JOINT, QWEN, DRIFT_K, seed, lr=rate, long=long)
    c["optim"]["lr"] = SLOW_RATE
    test = LONG[QWEN.test] if long else QWEN.test
    c["run"].update({"name": f"{test}-{arm}-K{DRIFT_K}-s{seed}", "arm": arm})
    return c


def fair_pilot_configs() -> list[dict]:
    """Seed 42, 5,000 steps: the joint arm (thresholds at 0.01) at each correction rate of the grid, and top-k with
    the correction at the grid's new rate (its pilots at the other two exist)."""
    out = [_joint_slow(SEEDS[0], rate, False, f"{JOINT_SLOW}-{rate_tag(rate)}") for rate in FAIR_GRID]
    arm = f"{JOINT_COMPETITOR}-{rate_tag(FAIR_GRID[0])}"
    return out + [config(arm, QWEN, DRIFT_K, SEEDS[0], lr=FAIR_GRID[0])]


def fair_rates(finals: list[dict]) -> dict | None:
    rates = {"joint": chosen_rate(finals, QWEN.test, DRIFT_K, JOINT_SLOW, FAIR_GRID),
             "topk": chosen_rate(finals, QWEN.test, DRIFT_K, JOINT_COMPETITOR, FAIR_GRID)}
    return None if None in rates.values() else rates


def fair_configs(finals: list[dict]) -> list[dict]:
    """Three seeds at 10,000 steps: the joint arm at its chosen correction rate, and top-k with the correction again
    only if its chosen rate is not gate 1's (1e-4); nothing until every pilot is in."""
    rates = fair_rates(finals)
    if rates is None:
        return []
    out = [_joint_slow(seed, rates["joint"], True, JOINT_SLOW) for seed in SEEDS]
    if rates["topk"] != CORRECTION_RATES[0]:
        for seed in SEEDS:
            c = config(JOINT_COMPETITOR, QWEN, DRIFT_K, seed, lr=rates["topk"], long=True)
            out.append(_renamed(c, TUNED, DRIFT_K))
    return out


def _beats(finals: list[dict], arm: str, competitor: str) -> dict | None:
    mine, theirs = _cell(finals, QWEN, arm, DRIFT_K), _cell(finals, QWEN, competitor, DRIFT_K)
    if not all(seed in mine and seed in theirs for seed in SEEDS):
        return None
    by_seed = [1 - mine[s]["kl"] / theirs[s]["kl"] for s in SEEDS]
    mean = statistics.fmean(by_seed)
    if not all(on_target(scored, DRIFT_K) for cell in (mine, theirs) for scored in cell.values()):
        standing = "off target"
    elif all(value >= LEAD for value in by_seed):
        standing = "leads"
    elif all(value > 0 for value in by_seed) and mean >= JOINT_BEATS:
        standing = "beats"
    else:
        standing = "neither"
    return {"by_seed": by_seed, "mean": mean, "standing": standing}


def fair_reading(finals: list[dict]) -> dict | None:
    """The joint arm (thresholds at 0.01) and the learned mask alone at rate 0.01, each against top-k with the
    correction at its chosen rate: leads (30% lower KL in every seed), beats (lower in every seed, 15% on average),
    neither. None until the pilots are in."""
    rates = fair_rates(finals)
    if rates is None:
        return None
    competitor = JOINT_COMPETITOR if rates["topk"] == CORRECTION_RATES[0] else TUNED
    return {"rates": rates, "competitor": competitor, "joint": _beats(finals, JOINT_SLOW, competitor),
            "mask_alone": _beats(finals, SLOW, competitor)}
