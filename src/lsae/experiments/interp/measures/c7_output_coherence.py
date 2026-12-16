"""C7 of the registered list: coherence of a unit's output, weighted by how often each arm uses the unit.

The two values belong to the unit ((layer, neuron, sign): the neuron's firings on one side of its mean), so they are
computed once in the unmodified model and are the same whatever the arm:

(a) ``concentration``: the unit's output vector (the neuron's row of the MLP's output projection, times -1 for the
    side below the mean) times the final normalisation's scale, through the unembedding; the vector of logits is
    centred on its mean over the vocabulary, and the value is the share of its sum of squares carried by its 25
    entries largest in absolute value. (It is the same for the two sides of a neuron.)
(b) ``output_score`` (Arad et al.): on the prompt "In my experience,", the neuron is set at the last position to its
    off value plus (minus, for the side below) ten times the unit's 99th-percentile deviation; with ``t`` the unit's
    top logit-lens token (the largest entry of the signed vector of (a)), the value is the gain over the unedited
    pass in (1 - rank of t / vocabulary) x probability of t, read at the last position.

The 99th-percentile deviation of a unit is taken over the tokens of the split's ``explain`` rows on which the neuron is
on the unit's side of the off value, the off value being the mask baseline of ``method@128``.

The same two values are computed for a uniform random sample of 2,000 units (the gate's random set). A condition's
score is the mean over the units it uses: every registered estimate (``stats.estimates``) with that condition's usage
of the pool's units, and paired differences between conditions (``stats.paired``). Nothing here runs a sparse model.
"""

import numpy as np
import torch

from lsae.experiments.interp import stats
from lsae.experiments.interp.passes import original_pass
from lsae.experiments.interp.pool import batches

PROMPT = "In my experience,"
TOP = 25                      # entries of the logit vector whose share of the squared mass is the concentration
PERCENTILE = 0.99
TIMES = 10.0                  # the unit is set to this many times its 99th-percentile deviation
RANDOM_UNITS = 2000
RANDOM_SEED = 7
MAX_VALUES = 3_000_000_000    # deviations held at once (float32): explain contexts are cut to stay under it
PARTS = ("concentration", "output_score")
ESTIMATES = ("usage_weighted", "fixed_layer_weights")
MARGIN = 0.05                 # of top-k's value at 128: the smallest difference that matters
BOOTSTRAP = 2000


def prompt_tokens(model) -> torch.Tensor:
    return model.to_tokens(PROMPT)


def side(units: np.ndarray, device) -> torch.Tensor:
    """+1 for a unit above the off value, -1 for one below."""
    return torch.as_tensor(1.0 - 2.0 * units[:, 2], dtype=torch.float32, device=device)


@torch.no_grad()
def logit_lens(model, units: np.ndarray, chunk: int = 128) -> dict:
    """(a) for each unit, and the token its signed output vector raises most."""
    device = model.W_U.device
    scale = model.ln_final.w.float() if hasattr(model.ln_final, "w") else None
    unembed = model.W_U.float()
    share, token = [], []
    for start in range(0, len(units), chunk):
        part = units[start:start + chunk]
        layers = torch.as_tensor(part[:, 0], device=device)
        neurons = torch.as_tensor(part[:, 1], device=device)
        vector = torch.stack([model.blocks[int(l)].mlp.W_out[int(n)].float() for l, n in zip(layers, neurons)])
        vector = vector * side(part, device)[:, None]
        if scale is not None:
            vector = vector * scale
        logits = vector @ unembed
        token.append(logits.argmax(-1).cpu())
        centred = (logits - logits.mean(-1, keepdim=True)).double().pow(2)
        share.append((centred.topk(min(TOP, centred.shape[-1]), dim=-1).values.sum(-1) / centred.sum(-1).clamp(min=1e-300)).cpu())
    return {"concentration": torch.cat(share).numpy(), "top_token": torch.cat(token).numpy().astype(np.int64)}


@torch.no_grad()
def deviation_percentile(model, rows: np.ndarray, baseline: torch.Tensor, units: np.ndarray, first: int, batch_contexts: int) -> dict:
    """The 99th percentile of each unit's deviation from the off value, over the tokens on the unit's side."""
    device = model.W_U.device
    positions = rows.shape[1] - first
    contexts = (rows.shape[0] // batch_contexts) * batch_contexts
    allowed = int(MAX_VALUES // max(len(units) * positions, 1)) // batch_contexts * batch_contexts
    contexts = min(contexts, max(allowed, batch_contexts))
    held = np.full((len(units), contexts * positions), np.nan, dtype=np.float32)
    by_layer = {}
    for layer in np.unique(units[:, 0]):
        index = np.flatnonzero(units[:, 0] == layer)
        by_layer[int(layer)] = (index, torch.as_tensor(units[index, 1], device=device), side(units[index], device),
                                torch.as_tensor(units[index, 2], device=device).bool())
    base = baseline.to(device).float()
    at = 0
    for batch in batches(rows[:contexts], batch_contexts, device):
        done = original_pass(model, batch, capture=True)
        width = batch.shape[0] * positions
        for layer, (index, neurons, sign, below) in by_layer.items():
            raw = done.raw[layer][:, first:, :][..., neurons].float().reshape(width, len(index))
            off = base[layer][neurons]
            on_side = torch.where(below, raw < off, raw >= off)          # as ``passes.signs`` splits the two sides
            deviation = torch.where(on_side, (raw - off) * sign, torch.full_like(raw, float("nan")))
            held[index, at:at + width] = deviation.T.cpu().numpy()
        at += width
    value, tokens_on_side = np.full(len(units), np.nan), np.zeros(len(units), dtype=np.int64)
    for i in range(len(units)):
        seen = held[i][np.isfinite(held[i])]
        tokens_on_side[i] = len(seen)
        if len(seen):
            value[i] = float(np.quantile(seen.astype(np.float64), PERCENTILE))
    return {"deviation": value, "tokens_on_side": tokens_on_side, "contexts": int(contexts), "tokens": int(contexts * positions)}


def arad(logits: torch.Tensor, token: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(1 - rank / vocabulary) of each row's token (rank 0 the largest logit), and its probability."""
    logits = logits.double()
    own = logits.gather(-1, token[:, None])
    rank = (logits > own).sum(-1)
    probability = logits.softmax(-1).gather(-1, token[:, None])[:, 0]
    return 1.0 - rank.double() / logits.shape[-1], probability


@torch.no_grad()
def output_scores(model, tokens: torch.Tensor, baseline: torch.Tensor, units: np.ndarray, deviation: np.ndarray,
                  top_token: np.ndarray, chunk: int = 64) -> dict:
    """(b) for each unit: one copy of the prompt per unit, the unit's neuron set at the last position."""
    device = model.W_U.device
    tokens = tokens.to(device)
    clean = original_pass(model, tokens).logits[:1, -1].float()
    n = len(units)
    out = {name: np.full(n, np.nan) for name in ("output_score", "steered_rank_part", "steered_probability", "clean_rank_part", "clean_probability")}
    usable = np.flatnonzero(np.isfinite(deviation))
    base = baseline.to(device).float()
    for start in range(0, len(usable), chunk):
        index = usable[start:start + chunk]
        part = units[index]
        layers = torch.as_tensor(part[:, 0], device=device)
        neurons = torch.as_tensor(part[:, 1], device=device)
        value = base[layers, neurons] + side(part, device) * TIMES * torch.as_tensor(deviation[index], dtype=torch.float32, device=device)

        def edit(layer: int, acts: torch.Tensor) -> torch.Tensor:
            here = (layers == layer).nonzero()[:, 0]
            if not len(here):
                return acts
            acts = acts.clone()
            acts[here, -1, neurons[here]] = value[here].to(acts.dtype)
            return acts

        steered = original_pass(model, tokens.expand(len(index), -1), edit=edit).logits[:, -1].float()
        token = torch.as_tensor(top_token[index], device=device)
        rank_s, p_s = arad(steered, token)
        rank_c, p_c = arad(clean.expand(len(index), -1), token)
        out["output_score"][index] = (rank_s * p_s - rank_c * p_c).cpu().numpy()
        out["steered_rank_part"][index], out["steered_probability"][index] = rank_s.cpu().numpy(), p_s.cpu().numpy()
        out["clean_rank_part"][index], out["clean_probability"][index] = rank_c.cpu().numpy(), p_c.cpu().numpy()
    return out


def unit_values(model, rows: np.ndarray, baseline: torch.Tensor, units: np.ndarray, first: int, batch_contexts: int,
                tokens: torch.Tensor) -> tuple[dict, dict]:
    """Both values for ``units`` ([n, 3], repeats allowed: each distinct unit is computed once)."""
    distinct, back = np.unique(units, axis=0, return_inverse=True)
    back = np.asarray(back).reshape(-1)
    lens = logit_lens(model, distinct)
    seen = deviation_percentile(model, rows, baseline, distinct, first, batch_contexts)
    steered = output_scores(model, tokens, baseline, distinct, seen["deviation"], lens["top_token"])
    values = {"concentration": lens["concentration"], "top_token": lens["top_token"], "deviation": seen["deviation"],
              "tokens_on_side": seen["tokens_on_side"], **steered}
    return ({name: value[back] for name, value in values.items()},
            {"distinct_units": int(len(distinct)), "explain_contexts": seen["contexts"], "explain_tokens": seen["tokens"]})


def random_units(layers: int, neurons: int, seed: int = RANDOM_SEED, n: int = RANDOM_UNITS) -> np.ndarray:
    """A uniform sample of units without replacement, [n, 3]."""
    total = layers * neurons * 2
    picks = np.sort(np.random.default_rng(seed).choice(total, size=min(n, total), replace=False))
    return np.stack([picks // (neurons * 2), (picks // 2) % neurons, picks % 2], axis=1).astype(np.int64)


# ------------------------------------------------------------------------------------------- estimates


def layer_mean(score: np.ndarray, layer: np.ndarray) -> float:
    values = [np.nanmean(score[layer == l]) for l in np.unique(layer) if np.isfinite(score[layer == l]).any()]
    return float(np.mean(values)) if values else float("nan")


def plain(score: np.ndarray, layer: np.ndarray) -> dict:
    """A uniform sample's mean over units, and the mean over layers of each layer's mean."""
    ok = np.isfinite(score)
    return {"mean": float(score[ok].mean()) if ok.any() else float("nan"), "fixed_layer_weights": layer_mean(score, layer),
            "median": float(np.median(score[ok])) if ok.any() else float("nan"), "units": int(len(score)), "scored": int(ok.sum())}


def one_estimate(score, usage, q, layer, estimate: str) -> float:
    if estimate == "usage_weighted":
        return stats.ratio(score, usage / q)
    if estimate == "uniform_over_units":
        return stats.ratio(score, 1 / q)
    if estimate == "fixed_layer_weights":
        return stats.layer_fixed(score, usage / q, layer)
    raise ValueError(estimate)


def resample(layer: np.ndarray, generator) -> np.ndarray:
    everything = np.arange(len(layer))
    return np.concatenate([generator.choice(everything[layer == l], size=int((layer == l).sum()), replace=True) for l in np.unique(layer)])


def against_random(score, usage, q, layer, random_score, random_layer, estimate: str, draws: int = BOOTSTRAP, seed: int = 0) -> dict:
    """A condition's estimate less the random set's (its plain mean; with fixed layer weights, the mean over layers of
    its layer means). The two samples are resampled apart, each within layers."""
    def other(index):
        if estimate == "fixed_layer_weights":
            return layer_mean(random_score[index], random_layer[index])
        return float(np.nanmean(random_score[index]))

    generator = np.random.default_rng(seed)
    boot = []
    for _ in range(draws):
        i, j = resample(layer, generator), resample(random_layer, generator)
        boot.append(one_estimate(score[i], usage[i], q[i], layer[i], estimate) - other(j))
    boot = np.array(boot)
    boot = boot[np.isfinite(boot)]
    return {"difference": one_estimate(score, usage, q, layer, estimate) - other(np.arange(len(random_score))),
            "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975)), "estimate": estimate, "level": 0.95}


def without_heavy(score, usage_a, usage_b, q, layer, draws: int = BOOTSTRAP) -> dict:
    """The usage-weighted difference without the draws in the top 1% by usage of either condition."""
    keep = (usage_a < np.quantile(usage_a, 0.99)) & (usage_b < np.quantile(usage_b, 0.99))
    result = stats.paired(score[keep], score[keep], usage_a[keep], usage_b[keep], q[keep], layer[keep], "usage_weighted", draws)
    return {**result, "estimate": "usage_weighted_without_top_1pct_of_either", "draws_left_out": int((~keep).sum())}


def contrast(score, usage_a, usage_b, q, layer, margin: float | None, draws: int = BOOTSTRAP) -> dict:
    out = {}
    for estimate in ESTIMATES:
        out[estimate] = stats.paired(score, score, usage_a, usage_b, q, layer, estimate, draws)
        out[estimate]["reading_without_margin"] = stats.reading(out[estimate])
        if margin is not None:
            out[estimate]["margin"] = margin
            out[estimate]["reading"] = stats.reading(out[estimate], margin)
    out["without_top_1pct"] = without_heavy(score, usage_a, usage_b, q, layer, draws)
    return out


def summarise(values: dict, random_values: dict, units: np.ndarray, random_set: np.ndarray, q: np.ndarray, usages: dict,
              draws: int = BOOTSTRAP) -> dict:
    """Every registered estimate of each condition, the contrasts, the noise floor and the gate, for both parts.
    ``usages`` is each condition's usage of the pool's draws."""
    layer, random_layer = units[:, 0], random_set[:, 0]
    out = {}
    for part in PARTS:
        score, random_score = values[part], random_values[part]
        conditions = {}
        for key, usage in usages.items():
            conditions[key] = {**stats.estimates(score, usage, q, layer), "draws_never_used": int((usage == 0).sum()),
                               "by_keep_rate": stats.by_keep_rate(score, usage, q)}
        margin = {}
        for estimate in ESTIMATES:
            top = conditions.get("topk@128", {}).get(estimate)
            margin[estimate] = abs(top) * MARGIN if top is not None and np.isfinite(top) else None

        def pair(a: str, b: str) -> dict | None:
            if a not in usages or b not in usages:
                return None
            read = contrast(score, usages[a], usages[b], q, layer, None, draws)
            for estimate in ESTIMATES:
                if margin[estimate] is not None:
                    read[estimate]["margin"] = margin[estimate]
                    read[estimate]["reading"] = stats.reading(read[estimate], margin[estimate])
            return read

        equal_kl = {f"{a} - {b}": pair(a, b) for a, b in (("method=topk@128", "topk@128"), ("method=cutoff@128", "cutoff@128"),
                                                           ("method=m2@128", "m2@128"), ("method=band@128", "band@128"))
                    if a in usages and b in usages}
        equal_count = {f"method@{count} - {arm}@{count}": pair(f"method@{count}", f"{arm}@{count}")
                       for count in (64, 128) for arm in ("topk", "cutoff", "m2", "band")
                       if f"method@{count}" in usages and f"{arm}@{count}" in usages}
        floor = pair("topk@128", "m2@128")
        control = pair("shuffled@128", "method@128")
        random_read = {"random": plain(random_score, random_layer), "conditions_less_random": {}}
        for key, usage in usages.items():
            random_read["conditions_less_random"][key] = {estimate: against_random(score, usage, q, layer, random_score, random_layer,
                                                                                    estimate, max(draws // 4, 50))
                                                          for estimate in ("usage_weighted", "uniform_over_units", "fixed_layer_weights")}
        gate = {"shuffled_less_method": control, **random_read}
        if control is not None:
            gate["shuffled_not_above_method"] = {estimate: not control[estimate]["low"] > 0 for estimate in ESTIMATES}
        gate["random_below_every_condition"] = {
            estimate: bool(all(read[estimate]["difference"] > 0 for read in random_read["conditions_less_random"].values()))
            for estimate in ("usage_weighted", "uniform_over_units", "fixed_layer_weights")}
        gate["random_below_every_condition_beyond_the_interval"] = {
            estimate: bool(all(read[estimate]["low"] > 0 for read in random_read["conditions_less_random"].values()))
            for estimate in ("usage_weighted", "uniform_over_units", "fixed_layer_weights")}
        out[part] = {"conditions": conditions, "margin": margin, "equal_kl": equal_kl, "equal_count": equal_count,
                     "noise_floor_topk_less_m2": floor if floor is not None else "missing: no checkpoint of m2@128", "gate": gate}
    return out


def run(ctx) -> dict:
    seed = ctx.seeds[0]
    arms = ctx.arms(seed)
    method = arms["method@128"]
    baseline = method.ready().baseline.detach().clone()
    first = method.first
    units, q = ctx.pool["units"], ctx.pool["q"]
    random_set = random_units(method.n_layers, method.n_neurons)
    tokens = prompt_tokens(ctx.model)
    both, how = unit_values(ctx.model, ctx.rows("explain"), baseline, np.concatenate([units, random_set]), first,
                            ctx.batch_contexts, tokens)
    values = {name: value[:len(units)] for name, value in both.items()}
    random_values = {name: value[len(units):] for name, value in both.items()}
    out = {"prompt": PROMPT, "prompt_tokens": tokens.reshape(-1).tolist(), "top": TOP, "percentile": PERCENTILE, "times": TIMES,
           "random_units": int(len(random_set)), "random_seed": RANDOM_SEED, "baseline_of": f"method@128, seed {seed}",
           "final_scale": bool(hasattr(ctx.model.ln_final, "w")), "vocabulary": int(ctx.model.W_U.shape[-1]),
           "pool_draws": int(len(units)), **how,
           "pool_units_without_a_deviation": int((~np.isfinite(values["deviation"])).sum()),
           "random_units_without_a_deviation": int((~np.isfinite(random_values["deviation"])).sum()),
           "conditions_present": sorted(arms), "seeds": {}}
    arrays = {"units": units, "q": q, "random_units": random_set}
    arrays.update({f"pool|{name}": value for name, value in values.items()})
    arrays.update({f"random|{name}": value for name, value in random_values.items()})
    for seed in ctx.seeds:
        present = sorted(ctx.arms(seed)) if seed != ctx.seeds[0] else sorted(arms)
        usages = {key: ctx.unit_usage(seed, key) for key in present if key in ctx.usages[str(seed)]}
        out["seeds"][str(seed)] = summarise(values, random_values, units, random_set, q, usages, 200 if ctx.quick else BOOTSTRAP)
        arrays.update({f"usage|{seed}|{key}": usage for key, usage in usages.items()})
    out["arrays"] = arrays
    return out
