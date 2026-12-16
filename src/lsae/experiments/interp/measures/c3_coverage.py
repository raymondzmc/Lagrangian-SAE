"""C3 of the registered list: how much of a unit's causal role in the unmodified model is covered by where a
condition keeps it. The card is in ``plans/2026-12-15-interpretability-search-ledger.md``.

Everything is measured in the unmodified model. For each unit of the pool, on ``CONTEXTS`` scoring contexts where it
fires (chosen once, the same for every condition):

- ``E_all``: the unit ablated everywhere (its activations on its side of the mean set to the mean, at every scored
  position), the KL from the clean pass to the edited one summed over the scored positions of those contexts.
- for a condition: the unit restored where the condition keeps it (the keep of the condition's own sparse pass on the
  same tokens, with the unit's sign as that pass sees it), giving ``E``; restored everywhere else, giving ``E_inverse``.
  ``recovery = 1 - E / E_all``, ``inverse = 1 - E_inverse / E_all``, ``score = min(recovery, 1 - inverse)``, and 0 if
  the condition keeps the unit on more than half the scored positions.
- three reference patterns with the same number of positions as the condition keeps for that unit, among the positions
  where the unit is on its side in the unmodified model (the only ones where restoring does anything): its largest
  deviations, random ones, its smallest. Each scored exactly as the condition's pattern.

Units whose ``E_all`` is under ``FLOOR`` nats a scored token are left out (``nan``) and counted.

Choices the card leaves open (all fixed here before any condition was read; see ``run`` for where each is applied):

- the contexts of a unit: of the first ``SUBSET`` scoring rows, those where the unit's largest same-side deviation is
  above the unit's median of that quantity over the rows; ``CONTEXTS`` of them drawn uniformly with a fixed seed;
- "the mean" is the off value of the first condition's mask (the calibration mean; the largest difference between
  conditions' off values is recorded);
- position 0 is neither ablated nor scored (no arm scores it);
- the count of a reference pattern is taken over the unit's contexts together, not in each context; reference sets are
  nested (a larger count adds positions to a smaller one), and the random order is one fixed permutation per unit;
- a condition that keeps the unit nowhere on its contexts scores 0 (the formula's value);
- recovery and inverse are not clipped.

The cost is one forward pass per (unit, context, distinct set of ablated positions): identical sets are run once, and a
different context (or pattern) is edited in each context of a batch. Progress is saved (``c3_coverage-stage.npz``: the
contexts and keep patterns; ``c3_coverage-progress.npz``: the units done), so a job that runs out of time is
continued by submitting the same command again.
"""

import os
import time

import numpy as np
import torch

from lsae.experiments.interp import pool, stats
from lsae.experiments.interp.passes import original_pass, signs, sparse_pass

CONTEXTS = 16            # scoring contexts per unit
SUBSET = 512             # scoring rows the contexts are chosen from
FLOOR = 1e-6             # nats a scored token: a unit under it is left out
JOBS = 32                # edited contexts per forward pass
CONTEXT_SEED, REFERENCE_SEED = 3, 4
PATTERNS = ("kept", "largest", "random", "smallest")
REFERENCES = PATTERNS[1:]
MARGIN = 0.03            # the smallest difference that matters (the card)
SAVE_EVERY = 300.0      # seconds between saves of the progress
CONTRASTS = (("method=topk@128", "topk@128", "confirmatory"), ("method=cutoff@128", "cutoff@128", "confirmatory"),
             ("method@64", "topk@64", "equal count"), ("method@64", "cutoff@64", "equal count"),
             ("method@128", "topk@128", "equal count"), ("method@128", "cutoff@128", "equal count"),
             ("shuffled@128", "method@128", "control"), ("topk@128", "m2@128", "noise floor"),
             ("cutoff@128", "topk@128", "descriptive"), ("band@128", "topk@128", "descriptive"))
GATED = ("topk@128", "cutoff@128", "method=topk@128", "method=cutoff@128")


# ------------------------------------------------------------------------------------------- the edit and the KL


def edit_units(baseline: torch.Tensor, layers: torch.Tensor, neurons: torch.Tensor, sides: torch.Tensor, where: torch.Tensor):
    """An edit for ``original_pass`` with a different unit in each context: in context ``c`` the neuron
    ``(layers[c], neurons[c])`` goes to its baseline at the positions ``where[c]`` (bool [contexts, positions]) where it
    is on the side ``sides[c]`` of the baseline (0 at or above, 1 below)."""
    rows_of = {layer: (layers == layer).nonzero().flatten() for layer in layers.unique().tolist()}

    def edit(at: int, acts: torch.Tensor) -> torch.Tensor:
        if at not in rows_of:
            return acts
        rows = rows_of[at].to(acts.device)
        neuron = neurons[rows].to(acts.device)
        off = baseline[at].to(acts.device)[neuron].to(acts.dtype)[:, None]
        value = acts[rows, :, neuron]                                     # [rows, positions]
        there = where[rows].to(acts.device) & (signs(value, off).bool() == sides[rows].to(acts.device).bool()[:, None])
        acts = acts.clone()
        acts[rows, :, neuron] = torch.where(there, off, value)
        return acts

    return edit


def kl_to_reference(reference_logits: torch.Tensor, reference_p: torch.Tensor, logits: torch.Tensor,
                    index: torch.Tensor | None = None, chunk: int = 8) -> torch.Tensor:
    """KL(reference || other) at every position, [contexts, positions], in nats; context ``i`` of ``logits`` is read
    against context ``index[i]`` of the reference. Written for passes that differ a little: with d the difference of
    the logits and m its mean under the reference, the KL is log(sum p exp(d - m)), which keeps its relative precision
    where the difference of two log-softmaxes in single precision is noise of about 1e-6 a token."""
    out = []
    for start in range(0, logits.shape[0], chunk):
        rows = slice(start, start + chunk) if index is None else index[start:start + chunk]
        p = reference_p[rows]
        d = logits[start:start + chunk].float() - reference_logits[rows]
        d -= (p * d).sum(-1, keepdim=True)
        d.expm1_()
        out.append(torch.log1p((p * d).sum(-1).clamp(min=0.0)))
    return torch.cat(out)


# ------------------------------------------------------------------------------------------- contexts and patterns


def _gather(per_layer: list, units: np.ndarray, local: np.ndarray, device) -> torch.Tensor:
    """``per_layer[layer][local[i], :, neuron]`` for each unit ``i``: [units, positions]."""
    out = torch.empty(len(units), per_layer[0].shape[1], dtype=per_layer[0].dtype, device=device)
    for layer in np.unique(units[:, 0]).tolist():
        chosen = np.nonzero(units[:, 0] == layer)[0]
        rows = torch.from_numpy(local[chosen]).to(per_layer[layer].device)
        neuron = torch.from_numpy(units[chosen, 1]).to(per_layer[layer].device)
        out[torch.from_numpy(chosen).to(device)] = per_layer[layer][rows, :, neuron].to(device)
    return out


def _usable(rows: np.ndarray, batch_contexts: int) -> np.ndarray:
    return rows[:rows.shape[0] // batch_contexts * batch_contexts]


@torch.no_grad()
def largest_deviations(model, baseline: torch.Tensor, units: np.ndarray, rows: np.ndarray, batch_contexts: int, first: int) -> np.ndarray:
    """Each unit's largest same-side deviation in each context of ``rows`` in the unmodified model: [contexts, units]."""
    device = baseline.device
    out = []
    by_layer = {layer: np.nonzero(units[:, 0] == layer)[0] for layer in np.unique(units[:, 0]).tolist()}
    for batch in pool.batches(rows, batch_contexts, device):
        raw = original_pass(model, batch, capture=True).raw
        found = torch.zeros(batch.shape[0], len(units), device=device)
        for layer, members in by_layer.items():
            neuron = torch.from_numpy(units[members, 1]).to(device)
            side = torch.from_numpy(units[members, 2]).to(device).bool()
            off = baseline[layer][neuron]
            value = raw[layer][:, first:].to(device)[..., neuron].float()
            on = signs(value, off).bool() == side
            found[:, torch.from_numpy(members).to(device)] = torch.where(on, (value - off).abs(), torch.zeros_like(value)).amax(1)
        out.append(found.cpu().numpy())
    return np.concatenate(out)


def choose_contexts(largest: np.ndarray, contexts: int = CONTEXTS, seed: int = CONTEXT_SEED) -> np.ndarray:
    """For each unit up to ``contexts`` rows where its largest deviation is above its median over the rows (and above
    zero), drawn uniformly: [units, contexts], ascending, -1 where there are fewer."""
    generator = np.random.default_rng(seed)
    chosen = np.full((largest.shape[1], contexts), -1, dtype=np.int64)
    for unit in range(largest.shape[1]):
        eligible = np.flatnonzero(largest[:, unit] > max(float(np.median(largest[:, unit])), 0.0))
        if len(eligible) > contexts:
            eligible = generator.choice(eligible, size=contexts, replace=False)
        chosen[unit, :len(eligible)] = np.sort(eligible)
    return chosen


def _batches_with(chosen: np.ndarray, rows: np.ndarray, batch_contexts: int, device):
    """The batches of ``rows`` that hold a chosen context, with which (unit, slot) each holds and at which row."""
    held = chosen >= 0
    for b, batch in enumerate(pool.batches(rows, batch_contexts, device)):
        unit, slot = np.nonzero(held & (chosen // batch_contexts == b))
        if len(unit):
            yield batch, unit, slot, chosen[unit, slot] % batch_contexts


@torch.no_grad()
def original_patterns(model, baseline: torch.Tensor, units: np.ndarray, chosen: np.ndarray, rows: np.ndarray,
                      batch_contexts: int, first: int) -> tuple[np.ndarray, np.ndarray]:
    """On each unit's contexts in the unmodified model: where it is on its side (bool [units, contexts, positions],
    scored positions only) and the size of its deviation there (0 elsewhere)."""
    device = baseline.device
    shape = (*chosen.shape, rows.shape[1])
    onside, deviation = np.zeros(shape, dtype=bool), np.zeros(shape, dtype=np.float32)
    for batch, unit, slot, local in _batches_with(chosen, rows, batch_contexts, device):
        raw = original_pass(model, batch, capture=True).raw
        value = _gather(raw, units[unit], local, device).float()
        off = baseline[torch.from_numpy(units[unit, 0]).to(device), torch.from_numpy(units[unit, 1]).to(device)][:, None]
        on = signs(value, off).bool() == torch.from_numpy(units[unit, 2]).to(device).bool()[:, None]
        on[:, :first] = False
        onside[unit, slot] = on.cpu().numpy()
        deviation[unit, slot] = torch.where(on, (value - off).abs(), torch.zeros_like(value)).cpu().numpy()
    return onside, deviation


@torch.no_grad()
def kept_patterns(arm, units: np.ndarray, chosen: np.ndarray, rows: np.ndarray, batch_contexts: int) -> np.ndarray:
    """Where the condition keeps each unit on the unit's contexts: kept by its own sparse pass, with the unit's sign in
    that pass (bool [units, contexts, positions], scored positions only)."""
    device = arm.ready().baseline.device
    kept = np.zeros((*chosen.shape, rows.shape[1]), dtype=bool)
    for batch, unit, slot, local in _batches_with(chosen, rows, batch_contexts, device):
        mask = arm.ready()
        done = sparse_pass(mask, batch, record=True)
        value = _gather(done.raw, units[unit], local, device)
        keep = _gather(done.kept, units[unit], local, device)
        off = mask.baseline[torch.from_numpy(units[unit, 0]).to(device), torch.from_numpy(units[unit, 1]).to(device)][:, None]
        keep &= signs(value, off).bool() == torch.from_numpy(units[unit, 2]).to(device).bool()[:, None]
        keep[:, :arm.first] = False
        kept[unit, slot] = keep.cpu().numpy()
    return kept


def unit_ablations(onside: np.ndarray, deviation: np.ndarray, kept: np.ndarray, generator) -> np.ndarray:
    """Every set of ablated positions a unit needs, bool [1 + 8 * conditions, contexts, positions]: first everything
    (``E_all``); then for each condition and each of ``PATTERNS`` (the condition's keep, then the references with the
    keep's count among the unit's on-side positions) the pattern restored and the pattern alone ablated (its inverse).
    ``onside``, ``deviation`` [contexts, positions]; ``kept`` [conditions, contexts, positions]."""
    positions = np.flatnonzero(onside.ravel())
    by_size = positions[np.argsort(-deviation.ravel()[positions], kind="stable")]
    order = {"largest": by_size, "random": generator.permutation(positions), "smallest": by_size[::-1]}
    out = [onside]
    for keep in kept:
        count = min(int(keep.sum()), len(positions))
        restored = [keep]
        for name in REFERENCES:
            reference = np.zeros(onside.size, dtype=bool)
            reference[order[name][:count]] = True
            restored.append(reference.reshape(onside.shape))
        for pattern in restored:
            out += [onside & ~pattern, onside & pattern]
    return np.stack(out)


def distinct_jobs(ablations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct non-empty (context, set of positions) among ``ablations`` [patterns, contexts, positions]: the
    context of each job [jobs], its positions [jobs, positions], and the job of each (pattern, context), -1 where
    nothing is ablated (the clean pass: no effect)."""
    job_of = np.full(ablations.shape[:2], -1, dtype=np.int64)
    slots, where = [], []
    for context in range(ablations.shape[1]):
        if not ablations[:, context].any():
            continue
        unique, inverse = np.unique(ablations[:, context], axis=0, return_inverse=True)
        some = unique.any(1)
        number = np.full(len(unique), -1, dtype=np.int64)
        number[some] = len(slots) + np.arange(int(some.sum()))
        job_of[:, context] = number[np.asarray(inverse).ravel()]
        slots += [context] * int(some.sum())
        where.append(unique[some])
    if not slots:
        return np.zeros(0, dtype=np.int64), np.zeros((0, ablations.shape[2]), dtype=bool), job_of
    return np.array(slots, dtype=np.int64), np.concatenate(where), job_of


@torch.no_grad()
def unit_effects(model, baseline: torch.Tensor, unit: np.ndarray, tokens: torch.Tensor, slots: np.ndarray, where: np.ndarray,
                 first: int, jobs: int = JOBS) -> np.ndarray:
    """The KL from the clean pass to the pass with the unit ablated at ``where[j]`` in context ``slots[j]`` of
    ``tokens``, summed over the scored positions: [jobs]."""
    device = tokens.device
    clean = original_pass(model, tokens).logits.float()
    p = clean.softmax(-1)
    slot, there = torch.from_numpy(slots).to(device), torch.from_numpy(where).to(device)
    out = []
    for start in range(0, len(slots), jobs):
        index = slot[start:start + jobs]
        same = torch.ones_like(index)
        edit = edit_units(baseline, same * int(unit[0]), same * int(unit[1]), same * int(unit[2]), there[start:start + jobs])
        logits = original_pass(model, tokens[index], edit=edit).logits
        out.append(kl_to_reference(clean, p, logits.to(device), index)[:, first:].double().sum(1).cpu())
        del logits
    return torch.cat(out).numpy() if out else np.zeros(0)


# ------------------------------------------------------------------------------------------- scores and the reading


def scores(effects: np.ndarray, kept: np.ndarray, positions: np.ndarray, floor: float = FLOOR) -> dict:
    """From ``effects`` [units, 1 + 8 * conditions] (the order of ``unit_ablations``), the kept count of each unit in
    each condition [units, conditions] and each unit's scored positions [units]: ``E_all``, ``scored`` (not under the
    floor), and per condition and pattern ``E``, ``E_inverse``, ``recovery``, ``inverse``, ``score``."""
    everything = effects[:, 0]
    scored = (positions > 0) & (everything >= floor * np.maximum(positions, 1))
    safe = np.where(scored, everything, np.nan)
    out = {"E_all": everything, "scored": scored, "conditions": []}
    for condition in range(kept.shape[1]):
        over_half = kept[:, condition] > 0.5 * positions
        block = {}
        for at, pattern in enumerate(PATTERNS):
            restored, alone = effects[:, 1 + 8 * condition + 2 * at], effects[:, 2 + 8 * condition + 2 * at]
            recovery, inverse = 1 - restored / safe, 1 - alone / safe
            score = np.minimum(recovery, 1 - inverse)
            score = np.where(over_half & scored, 0.0, score)
            block[pattern] = {"E": restored, "E_inverse": alone, "recovery": recovery, "inverse": inverse, "score": score}
        out["conditions"].append(block)
    return out


def _paired(a, b, usage_a, usage_b, q, layer, draws, margin=MARGIN) -> dict:
    """Arm a less arm b on every registered estimate, each with its interval and reading."""
    out = {}
    for estimate in ("usage_weighted", "uniform_over_units", "fixed_layer_weights"):
        out[estimate] = stats.paired(a, b, usage_a, usage_b, q, layer, estimate=estimate, draws=draws)
        out[estimate]["reading"] = stats.reading(out[estimate], margin)
    light_a = np.where(usage_a >= np.quantile(usage_a, 0.99), np.nan, a)
    light_b = np.where(usage_b >= np.quantile(usage_b, 0.99), np.nan, b)
    out["without_top_1pct_by_usage"] = stats.paired(light_a, light_b, usage_a, usage_b, q, layer, draws=draws)
    out["without_top_1pct_by_usage"]["reading"] = stats.reading(out["without_top_1pct_by_usage"], margin)
    return out


def read(arrays: dict, draws: int = 2000) -> dict:
    """Every registered reading from the per-draw arrays ``run`` saves (and nothing else): per condition the estimates
    of the score and of each reference's, the gate, and the contrasts between conditions."""
    layer, q = arrays["units"][:, 0], arrays["q"]
    names = [name.split("|") for name in arrays if name.endswith("|usage")]
    seeds = sorted({name[0] for name in names})
    keys = list(dict.fromkeys(name[1] for name in names))

    def get(key: str, what: str) -> np.ndarray:
        return stats.mean_over_seeds([np.asarray(arrays[f"{seed}|{key}|{what}"], dtype=np.float64) for seed in seeds])

    scored = np.asarray(arrays["scored"], dtype=bool)
    out = {"seeds": seeds, "draws": int(len(q)), "distinct_units": int(len(np.unique(arrays["units"], axis=0))),
           "left_out_under_floor": int((~scored & (arrays["positions"] > 0)).sum()),
           "left_out_no_context": int((arrays["positions"] == 0).sum()),
           "margin": MARGIN, "bootstrap_draws": draws, "conditions": {}, "contrasts": {}, "missing": []}
    for key in keys:
        usage, score, rate, kept = get(key, "usage"), get(key, "kept|score"), get(key, "keep_rate"), get(key, "kept_positions")
        block = {"score": {pattern: stats.estimates(get(key, f"{pattern}|score"), usage, q, layer) for pattern in PATTERNS},
                 "recovery": stats.estimates(get(key, "kept|recovery"), usage, q, layer),
                 "inverse": stats.estimates(get(key, "kept|inverse"), usage, q, layer),
                 "keep_rate": {"usage_weighted": stats.ratio(np.where(scored, rate, np.nan), usage / q),
                               "uniform_over_units": stats.ratio(np.where(scored, rate, np.nan), 1 / q)},
                 "kept_nowhere_on_its_contexts": int(((kept == 0) & scored).sum()),
                 "kept_on_over_half": int(((rate > 0.5) & scored).sum()),
                 "by_keep_rate": stats.by_keep_rate(score, usage, q),
                 "less_reference": {name: _paired(score, get(key, f"{name}|score"), usage, usage, q, layer, draws, 0.0)
                                    for name in REFERENCES}}
        random_less_smallest = stats.paired(get(key, "random|score"), get(key, "smallest|score"), usage, usage, q, layer, draws=draws)
        above_random = block["less_reference"]["random"]["usage_weighted"]
        block["gate"] = {"condition_less_random": above_random, "random_less_smallest": random_less_smallest,
                         "passed": bool(above_random["low"] > 0 and random_less_smallest["low"] > 0)}
        out["conditions"][key] = block
    for a, b, role in CONTRASTS:
        if a not in keys or b not in keys:
            out["missing"].append({"contrast": f"{a} less {b}", "role": role, "absent": [k for k in (a, b) if k not in keys]})
            continue
        ua, ub = get(a, "usage"), get(b, "usage")
        sa, sb = get(a, "kept|score"), get(b, "kept|score")
        ka, kb = get(a, "kept_positions"), get(b, "kept_positions")
        both = (ka > 0) & (kb > 0)
        close = both & (np.abs(ka - kb) <= 0.2 * np.maximum(ka, kb))
        finite = np.isfinite(sa) & np.isfinite(sb)
        block = {"role": role, "score": _paired(sa, sb, ua, ub, q, layer, draws),
                 "recovery": _paired(get(a, "kept|recovery"), get(b, "kept|recovery"), ua, ub, q, layer, draws),
                 "one_minus_inverse": _paired(1 - get(a, "kept|inverse"), 1 - get(b, "kept|inverse"), ua, ub, q, layer, draws),
                 "keep_rate": _paired(get(a, "keep_rate"), get(b, "keep_rate"), ua, ub, q, layer, draws, 0.0),
                 # at matched keep rate: each score less its reference of the same count, and the units both keep on
                 # nearly the same number of positions
                 "score_less_largest_reference": _paired(sa - get(a, "largest|score"), sb - get(b, "largest|score"), ua, ub, q, layer, draws),
                 "score_less_random_reference": _paired(sa - get(a, "random|score"), sb - get(b, "random|score"), ua, ub, q, layer, draws),
                 "kept_by_both": {"units": int((both & finite).sum()),
                                  **_paired(np.where(both, sa, np.nan), np.where(both, sb, np.nan), ua, ub, q, layer, draws)},
                 "kept_counts_within_20pct": {"units": int((close & finite).sum()),
                                              **_paired(np.where(close, sa, np.nan), np.where(close, sb, np.nan), ua, ub, q, layer, draws)},
                 "units_a_above": int((sa[finite] > sb[finite]).sum()), "units_b_above": int((sb[finite] > sa[finite]).sum()),
                 "units_equal": int((sa[finite] == sb[finite]).sum())}
        out["contrasts"][f"{a} less {b}"] = block
    gated = [key for key in GATED if key in keys]
    out["gate"] = {"rule": "random positions score below the condition's pattern and the smallest deviations below random "
                           "(usage-weighted, 95% interval clear of zero), in each condition of the confirmatory contrasts",
                   "conditions": {key: out["conditions"][key]["gate"]["passed"] for key in gated},
                   "passed": bool(gated) and all(out["conditions"][key]["gate"]["passed"] for key in gated),
                   "noise_floor": "topk@128 less m2@128" if "topk@128 less m2@128" in out["contrasts"] else "missing: m2@128 has no checkpoint"}
    return out


# ------------------------------------------------------------------------------------------- the run


def _save(path, **arrays) -> None:
    temporary = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def run(ctx, draws: int = 2000) -> dict:
    started = time.time()
    seeds = list(ctx.seeds)
    drawn, q = np.asarray(ctx.pool["units"]), np.asarray(ctx.pool["q"])
    units, draw_of = np.unique(drawn, axis=0, return_inverse=True)        # each distinct unit is measured once
    draw_of = np.asarray(draw_of).ravel()
    arms = ctx.arms(seeds[0])
    keys = list(arms)
    first = next(iter(arms.values())).first
    baseline = next(iter(arms.values())).ready().baseline.detach().clone()
    device = baseline.device
    off_value_spread = max(float((arm.ready().baseline - baseline).abs().max()) for arm in arms.values())
    rows = _usable(ctx.rows("score")[:SUBSET], ctx.batch_contexts)
    scored_positions = rows.shape[1] - first
    conditions = [(seed, key) for seed in seeds for key in keys]

    stage_path, progress_path = ctx.out / "c3_coverage-stage.npz", ctx.out / "c3_coverage-progress.npz"
    ctx.out.mkdir(parents=True, exist_ok=True)
    stage = None
    if stage_path.exists():
        found = np.load(stage_path)
        if (np.array_equal(found["units"], units) and list(found["conditions"]) == [f"{s}|{k}" for s, k in conditions]
                and found["rows"].shape == rows.shape and np.array_equal(found["rows"], rows)):
            stage = {name: found[name] for name in found.files}
            print(f"c3: contexts and keep patterns read from {stage_path}", flush=True)
    if stage is None:
        largest = largest_deviations(ctx.model, baseline, units, rows, ctx.batch_contexts, first)
        chosen = choose_contexts(largest)
        onside, deviation = original_patterns(ctx.model, baseline, units, chosen, rows, ctx.batch_contexts, first)
        kept = []
        for seed in seeds:
            for key, arm in ctx.arms(seed).items():
                if arm.first != first:
                    raise ValueError(f"{key} scores from position {arm.first}, not {first}")
                kept.append(kept_patterns(arm, units, chosen, rows, ctx.batch_contexts))
                print(f"c3: s{seed} {key}: kept on {kept[-1].sum() / max(onside.sum(), 1):.4f} of the on-side positions "
                      f"({time.time() - started:.0f}s)", flush=True)
        stage = {"units": units, "conditions": np.array([f"{s}|{k}" for s, k in conditions]), "rows": rows, "chosen": chosen,
                 "onside": onside, "deviation": deviation, "kept": np.stack(kept, axis=1)}
        _save(stage_path, **stage)
        if progress_path.exists():
            os.replace(progress_path, progress_path.with_name(progress_path.name + ".stale"))
    chosen, onside, deviation, kept = stage["chosen"], stage["onside"], stage["deviation"], stage["kept"]

    patterns = 1 + 8 * len(conditions)
    effects, done = np.full((len(units), patterns), np.nan), np.zeros(len(units), dtype=bool)
    jobs_run, forwards_naive = 0, 0
    if progress_path.exists():
        found = np.load(progress_path)
        if found["effects"].shape == effects.shape:
            effects, done = found["effects"], found["done"]
            jobs_run, forwards_naive = int(found["jobs_run"]), int(found["forwards_naive"])
            print(f"c3: {int(done.sum())} of {len(units)} units read from {progress_path}", flush=True)
    measured_from, saved_at, jobs_here = time.time(), time.time(), 0
    for unit in np.flatnonzero(~done):
        held = np.flatnonzero(chosen[unit] >= 0)
        if len(held):
            generator = np.random.default_rng([REFERENCE_SEED, *units[unit].tolist()])
            ablations = unit_ablations(onside[unit, held], deviation[unit, held], kept[unit][:, held], generator)
            slots, where, job_of = distinct_jobs(ablations)
            tokens = torch.from_numpy(np.array(rows[chosen[unit, held]], dtype=np.int64)).to(device)
            effect = np.append(unit_effects(ctx.model, baseline, units[unit], tokens, slots, where, first), 0.0)
            effects[unit] = effect[job_of].sum(1)              # job -1 (nothing ablated) reads the appended 0
            jobs_run, jobs_here, forwards_naive = jobs_run + len(slots), jobs_here + len(slots), forwards_naive + ablations.any(-1).sum()
        done[unit] = True
        if time.time() - saved_at > SAVE_EVERY:
            _save(progress_path, effects=effects, done=done, jobs_run=jobs_run, forwards_naive=forwards_naive)
            saved_at = time.time()
            rate = jobs_here / max(time.time() - measured_from, 1e-9)
            print(f"c3: {int(done.sum())} of {len(units)} units, {jobs_run} passes, {rate:.1f} a second "
                  f"({time.time() - started:.0f}s)", flush=True)
    _save(progress_path, effects=effects, done=done, jobs_run=jobs_run, forwards_naive=forwards_naive)

    positions = (chosen >= 0).sum(1) * scored_positions
    kept_count = kept.sum((2, 3))                                             # [units, conditions]
    result = scores(effects, kept_count, positions)
    arrays = {"units": drawn, "q": q, "distinct_index": draw_of, "contexts": chosen[draw_of], "positions": positions[draw_of],
              "onside_positions": onside.sum((1, 2))[draw_of], "E_all": result["E_all"][draw_of], "scored": result["scored"][draw_of],
              "E_all_a_token": (result["E_all"] / np.maximum(positions, 1))[draw_of]}
    for at, (seed, key) in enumerate(conditions):
        name = f"s{seed}|{key}"
        arrays[f"{name}|usage"] = ctx.unit_usage(seed, key)
        arrays[f"{name}|kept_positions"] = kept_count[draw_of, at].astype(np.float64)
        arrays[f"{name}|kept_onside_positions"] = (kept[:, at] & onside).sum((1, 2))[draw_of].astype(np.float64)
        arrays[f"{name}|keep_rate"] = (kept_count[:, at] / np.maximum(positions, 1))[draw_of]
        for pattern in PATTERNS:
            for what, value in result["conditions"][at][pattern].items():
                arrays[f"{name}|{pattern}|{what}"] = value[draw_of]
    measuring = time.time() - measured_from
    return {"card": "plans/2026-12-15-interpretability-search-ledger.md, C3", "seeds": seeds, "conditions_present": keys,
            "contexts_a_unit": CONTEXTS, "rows_contexts_are_chosen_from": int(rows.shape[0]), "scored_positions_a_context": int(scored_positions),
            "floor_nats_a_token": FLOOR, "off_value_from": keys[0], "largest_off_value_difference_between_conditions": off_value_spread,
            "units_with_fewer_contexts": int(((chosen >= 0).sum(1) < CONTEXTS).sum()),
            "passes": {"run": int(jobs_run), "without_sharing": int(forwards_naive), "in_this_job": int(jobs_here),
                       "seconds_in_this_job": measuring, "a_second": jobs_here / max(measuring, 1e-9)},
            **read(arrays, draws), "seconds_measure": time.time() - started, "arrays": arrays}
