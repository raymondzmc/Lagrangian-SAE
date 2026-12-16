"""C2 of the registered list: the effect of one kept firing. Supporting (the mechanism of the KL gain), not a measure
of interpretability. The card is in ``plans/2026-12-15-interpretability-search-ledger.md``.

Tokens (context, position) are drawn once, uniformly, one per context of the scoring rows, and are the same for every
condition. In each condition, at each token, one of the firings the condition keeps there is drawn uniformly (over all
layers) and four numbers are taken, each a KL in nats summed over the token's position and the later ones:

- ``effect``: the firing switched off (set to the neuron's mean, out of the keep) in the condition's sparse model,
  KL from the unedited sparse pass to the edited one; ``own`` is the part at the firing's own position.
- ``resample``: the firing set to the same neuron's activation at another token of the batch (the token drawn in the
  neighbouring context, read from the same unedited sparse pass before the mask) in place of its mean.
- ``original``: the same neuron at the same position set to the mask's off value in the unmodified model, KL from the
  unmodified model's clean pass.

Choices the card leaves open, all made here before any arm was read:

- The firing is the ``floor(u * count)``-th of the token's kept firings in (layer, neuron) order, with one ``u`` per
  token shared by every condition (each draw is uniform; conditions get neighbouring firings where their keeps agree).
- The donor of the resampling is the token of the context paired with this one (index ``i ^ 1``); its value is the
  activation the layer computed there (``raw``), not the masked value (which is the mean wherever the donor is dropped,
  and would make the resampling the mean ablation again on most tokens). The keep is left as it was.
- The floor of each of the four numbers is the 10th percentile of that number in ``topk@128`` on discovery.
- The estimate with fixed layer weights is the mean over layers of the median within the layer.
- A token where a condition keeps nothing has no firing there (``nan``), and is counted.

``readings`` computes every reported number from the per-firing arrays alone, so a reader can redo it from the npz.
"""

import gc
import json

import numpy as np
import torch

from lsae.experiments.interp import context as C, passes

TOKENS = 2048
TOKEN_SEED = 20261215
BATCH = 32                      # contexts in a batch; halved when the memory runs out
FLOOR_OF, FLOOR_PERCENTILE = "topk@128", 10
MARGIN_SHARE = 0.10             # the smallest difference that matters: this share of top-k's median
DRAWS = 2000
FIELDS = ("effect", "own", "resample", "original")
STATS = ("median", "mean", "share_under_floor", "median_by_count", "mean_by_count", "share_under_floor_by_count",
         "median_fixed_layers")
# a less b; the first two are the registered confirmatory contrasts
EQUAL_KL = (("method=topk@128", "topk@128"), ("method=cutoff@128", "cutoff@128"))
EQUAL_COUNT = (("method@64", "topk@64"), ("method@64", "cutoff@64"), ("method@128", "topk@128"), ("method@128", "cutoff@128"))
GATE = ("method@128", "shuffled@128")
NOISE = ("topk@128", "m2@128")
OTHER = (("method=m2@128", "m2@128"), ("method=band@128", "band@128"), ("method@128", "band@128"), ("cutoff@128", "topk@128"),
         ("cutoff@64", "topk@64"))


# ------------------------------------------------------------------------------------------- the passes


def choose_tokens(contexts: int, positions: int, first: int, n: int, seed: int = TOKEN_SEED) -> dict:
    """One token in each of ``n`` contexts (an even number: contexts are paired for the resampling), and the number
    that picks the firing at it."""
    n = min(n, contexts) // 2 * 2
    generator = np.random.default_rng(seed)
    return {"context": generator.choice(contexts, size=n, replace=False).astype(np.int64),
            "position": generator.integers(first, positions, size=n).astype(np.int64),
            "u": generator.random(n)}


def _set_firings(firings: torch.Tensor, values: torch.Tensor):
    """An edit for ``sparse_pass``: each firing (context, position, layer, neuron) takes its value; the keep stays."""

    def edit(layer: int, raw: torch.Tensor, out: torch.Tensor, keep: torch.Tensor):
        rows = firings[:, 2] == layer
        if not bool(rows.any()):
            return out, keep
        c, p, n = (firings[rows, i].to(out.device) for i in (0, 1, 3))
        out = out.clone()
        out[c, p, n] = values[rows].to(out.device, out.dtype)
        return out, keep

    return edit


def _off_in_original(baseline: torch.Tensor, firings: torch.Tensor, seen: torch.Tensor):
    """An edit for ``original_pass``: each firing's neuron at that one position goes to the mask's off value. ``seen``
    receives what the unmodified model had there."""

    def edit(layer: int, acts: torch.Tensor) -> torch.Tensor:
        rows = firings[:, 2] == layer
        if not bool(rows.any()):
            return acts
        c, p, n = (firings[rows, i].to(acts.device) for i in (0, 1, 3))
        seen[rows] = acts[c, p, n].to(seen.device, seen.dtype)
        acts = acts.clone()
        acts[c, p, n] = baseline[layer].to(acts.device)[n].to(acts.dtype)
        return acts

    return edit


def _sums(kl: torch.Tensor, later: torch.Tensor, rows: torch.Tensor, position: torch.Tensor):
    return (kl * later).sum(1), kl[rows, position], (kl * ~later).sum(1)


@torch.no_grad()
def measure_batch(model, arms: dict, tokens: torch.Tensor, position: torch.Tensor, u: torch.Tensor) -> dict:
    """Every condition on one batch: per condition, a dict of arrays, one entry a context (``nan`` or -1 where the
    condition keeps nothing at the token). Context ``i`` of the batch is paired with ``i ^ 1``."""
    contexts, length = tokens.shape
    if contexts % 2:
        raise ValueError("a batch is pairs of contexts")
    home = tokens.device
    rows = torch.arange(contexts, device=home)
    partner = rows ^ 1
    later = torch.arange(length, device=home)[None, :] >= position[:, None]
    clean = passes.original_pass(model, tokens).logits.to(home)
    out = {}
    for key, arm in arms.items():
        mask = arm.ready()
        ref = passes.sparse_pass(mask, tokens, record=True)
        kept_at = torch.stack([k[rows, position] for k in ref.kept], dim=1)            # [contexts, layers, neurons]
        raw_at = torch.stack([r[rows, position].float() for r in ref.raw], dim=1)
        ref.raw.clear()
        ref.kept.clear()
        layers, neurons = kept_at.shape[1:]
        flat = kept_at.flatten(1)
        count = flat.sum(1)
        valid = count > 0
        target = (u.to(home) * count).floor().long().clamp(max=(count - 1).clamp(min=0)) + 1
        index = torch.searchsorted(flat.cumsum(1), target[:, None]).squeeze(1).clamp(max=flat.shape[1] - 1)
        layer, neuron = index // neurons, index % neurons
        value = raw_at[rows, layer, neuron]
        baseline = mask.baseline.to(home).float()
        off = baseline[layer, neuron]
        scale = torch.stack([mask._scale(l).to(home).float().expand(neurons) for l in range(layers)])[layer, neuron]
        donor = raw_at[partner, layer, neuron]
        firings = torch.stack([rows, position, layer, neuron], dim=1)[valid]
        del kept_at, raw_at, flat

        def missing(x: torch.Tensor) -> np.ndarray:
            return torch.where(valid, x.double(), torch.full_like(x, float("nan"), dtype=torch.float64)).cpu().numpy()

        edited = passes.sparse_pass(arm.ready(), tokens, edit=passes.switch_off(mask, firings)).logits
        effect, own, before = _sums(passes.kl_per_token(ref.logits, edited), later, rows, position)
        del edited
        edited = passes.sparse_pass(arm.ready(), tokens, edit=_set_firings(firings, donor[valid])).logits
        resample, resample_own, _ = _sums(passes.kl_per_token(ref.logits, edited), later, rows, position)
        del edited, ref
        seen = torch.full((int(valid.sum()),), float("nan"), device=home)
        edited = passes.original_pass(model, tokens, edit=_off_in_original(mask.baseline, firings, seen)).logits.to(home)
        original, original_own, _ = _sums(passes.kl_per_token(clean, edited), later, rows, position)
        del edited
        in_original = torch.full((contexts,), float("nan"), device=home)
        in_original[valid] = seen
        out[key] = {"layer": torch.where(valid, layer, -1).cpu().numpy(), "neuron": torch.where(valid, neuron, -1).cpu().numpy(),
                    "sign": torch.where(valid, passes.signs(value, off), -1).cpu().numpy(),
                    "magnitude": missing((value - off).abs() / scale), "deviation": missing((value - off).abs()),
                    "count": count.cpu().numpy().astype(np.int64),
                    "effect": missing(effect), "own": missing(own), "before": missing(before),
                    "resample": missing(resample), "resample_own": missing(resample_own),
                    "donor_deviation": missing((donor - off).abs()),
                    "original": missing(original), "original_own": missing(original_own),
                    "original_deviation": missing((in_original - off).abs())}
    return out


def measure(model, arms: dict, rows: np.ndarray, chosen: dict, batch: int = BATCH, say=None) -> tuple[dict, list[int]]:
    """Every condition on every chosen token: per condition, arrays over the tokens; and the batch sizes used."""
    device = next(iter(arms.values())).ready().baseline.device
    n = len(chosen["context"])
    parts, sizes, start = [], [], 0
    while start < n:
        stop = min(start + batch, n)
        index = chosen["context"][start:stop]
        try:
            tokens = torch.from_numpy(np.stack([np.asarray(rows[i], dtype=np.int64) for i in index.tolist()])).to(device)
            got = measure_batch(model, arms, tokens, torch.from_numpy(chosen["position"][start:stop]).to(device),
                                torch.from_numpy(chosen["u"][start:stop]).to(device))
        except getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError):
            if batch <= 2:
                raise
            batch //= 2
            gc.collect()
            torch.cuda.empty_cache()
            if say:
                say(f"out of memory: {batch} contexts a batch from token {start}")
            continue
        parts.append(got)
        sizes.append(stop - start)
        start = stop
        if say:
            say(f"{start} of {n} tokens")
    return {key: {name: np.concatenate([part[key][name] for part in parts]) for name in parts[0][key]} for key in arms}, sizes


# ------------------------------------------------------------------------------------------- the readings


def weighted_median(x: np.ndarray, w: np.ndarray) -> float:
    if not len(x):
        return float("nan")
    order = np.argsort(x, kind="stable")
    total = np.cumsum(w[order])
    return float(x[order][np.searchsorted(total, 0.5 * total[-1])])


def stat(name: str, x: np.ndarray, count: np.ndarray, layer: np.ndarray, floor: float) -> float:
    """One summary of a condition's per-firing values (``nan`` entries are tokens without a firing)."""
    ok = np.isfinite(x)
    x, w, layer = x[ok], count[ok].astype(np.float64), layer[ok]
    if not len(x):
        return float("nan")
    if name == "median":
        return float(np.median(x))
    if name == "mean":
        return float(x.mean())
    if name == "share_under_floor":
        return float((x < floor).mean())
    if name == "median_by_count":
        return weighted_median(x, w)
    if name == "mean_by_count":
        return float((x * w).sum() / w.sum())
    if name == "share_under_floor_by_count":
        return float(((x < floor) * w).sum() / w.sum())
    if name == "median_fixed_layers":
        return float(np.mean([np.median(x[layer == l]) for l in np.unique(layer)]))
    raise ValueError(name)


def thirds(n_layers: int) -> list[np.ndarray]:
    return [part for part in np.array_split(np.arange(n_layers), 3) if len(part)]


def summary(cond: dict, field: str, floor: float, n_layers: int) -> dict:
    x, count, layer = cond[field], cond["count"], cond["layer"]
    out = {name: stat(name, x, count, layer, floor) for name in STATS}
    out["firings"] = int(np.isfinite(x).sum())
    out["tokens_without_a_firing"] = int((~np.isfinite(x)).sum())
    out["by_layer_third"] = []
    for part in thirds(n_layers):
        inside = np.isin(layer, part)
        out["by_layer_third"].append({"layers": [int(part[0]), int(part[-1])], "firings": int((inside & np.isfinite(x)).sum()),
                                      **{name: stat(name, x[inside], count[inside], layer[inside], floor)
                                         for name in ("median", "mean", "share_under_floor")}})
    return out


def _interval(point: float, boot: list[float], level: float = 0.95) -> dict:
    boot = np.array(boot, dtype=np.float64)
    boot = boot[np.isfinite(boot)]
    tail = (1 - level) / 2
    if not len(boot):
        return {"difference": point, "low": float("nan"), "high": float("nan")}
    return {"difference": point, "low": float(np.quantile(boot, tail)), "high": float(np.quantile(boot, 1 - tail))}


def contrast(a: dict, b: dict, field: str, floor: float, n_layers: int, draws: int = DRAWS, seed: int = 0, detail: bool = True) -> dict:
    """Condition a less condition b on every summary, with a bootstrap over tokens (the same tokens drawn for both).
    With ``detail`` also the difference of medians within each third of the layers and within each tenth of the
    tokens by the count a keeps there (b's count where a's is the same everywhere)."""
    xa, xb = a[field], b[field]
    n = len(xa)
    parts = {}        # name -> (mask over a's tokens, mask over b's tokens, statistic)
    for name in STATS:
        parts[name] = (np.ones(n, bool), np.ones(n, bool), name)
    groups = {"by_layer_third": [], "by_count_decile": []}
    if detail:
        for part in thirds(n_layers):
            name = f"third|{part[0]}-{part[-1]}"
            parts[name] = (np.isin(a["layer"], part), np.isin(b["layer"], part), "median")
            groups["by_layer_third"].append((name, {"layers": [int(part[0]), int(part[-1])]}))
        by = a["count"] if len(np.unique(a["count"])) > 1 else b["count"]
        whose = "a" if len(np.unique(a["count"])) > 1 else "b"
        if len(np.unique(by)) > 1:
            order = np.argsort(by, kind="stable")
            for at, members in enumerate(np.array_split(order, 10)):
                inside = np.zeros(n, bool)
                inside[members] = True
                name = f"decile|{at}"
                parts[name] = (inside, inside, "median")
                groups["by_count_decile"].append((name, {"count_of": whose, "count_low": int(by[members].min()),
                                                         "count_high": int(by[members].max()), "tokens": int(len(members))}))

    def one(index: np.ndarray) -> dict:
        got = {}
        for name, (in_a, in_b, which) in parts.items():
            ia, ib = index[in_a[index]], index[in_b[index]]
            got[name] = (stat(which, xa[ia], a["count"][ia], a["layer"][ia], floor), stat(which, xb[ib], b["count"][ib], b["layer"][ib], floor))
        return got

    point = one(np.arange(n))
    generator = np.random.default_rng(seed)
    boot = {name: [] for name in parts}
    for _ in range(draws):
        for name, (va, vb) in one(generator.integers(0, n, n)).items():
            boot[name].append(va - vb)
    out = {"a_firings": int(np.isfinite(xa).sum()), "b_firings": int(np.isfinite(xb).sum())}
    for name in STATS:
        va, vb = point[name]
        out[name] = {"a": va, "b": vb, **_interval(va - vb, boot[name])}
    both = np.isfinite(xa) & np.isfinite(xb)
    out["tokens_scored_in_both"] = int(both.sum())
    out["share_of_tokens_a_above_b"] = float((xa[both] > xb[both]).mean()) if both.any() else float("nan")
    out["median_of_paired_differences"] = float(np.median(xa[both] - xb[both])) if both.any() else float("nan")
    for group, members in groups.items():
        out[group] = [{**about, "a": point[name][0], "b": point[name][1], **_interval(point[name][0] - point[name][1], boot[name])}
                      for name, about in members]
    return out


def read(result: dict, margin: float) -> str:
    """ahead / behind when the interval is clear of zero and the difference is at least the margin; else level."""
    if not np.isfinite(result["low"]) or not np.isfinite(margin):
        return "not read"
    if result["low"] > 0 and result["difference"] >= margin:
        return "ahead"
    if result["high"] < 0 and result["difference"] <= -margin:
        return "behind"
    return "level"


def readings(per: dict, n_layers: int, floors: dict | None = None, draws: int = DRAWS) -> dict:
    """Every registered reading from the per-firing arrays ``per[condition][field]``. ``floors`` (per field) are the
    numbers carried from discovery; without them they are taken here from ``topk@128``."""
    if floors is None:
        base = per[FLOOR_OF]
        floors = {field: float(np.nanpercentile(base[field], FLOOR_PERCENTILE)) for field in FIELDS}
    out = {"floor": {"of": FLOOR_OF, "percentile": FLOOR_PERCENTILE, **floors}, "conditions": {}, "contrasts": {}}
    for key, cond in per.items():
        out["conditions"][key] = {
            "count_a_token": float(cond["count"].mean()),
            "tokens": int(len(cond["count"])),
            "kl_before_the_firing_max": float(np.nanmax(cond["before"])) if np.isfinite(cond["before"]).any() else float("nan"),
            "magnitude_median": float(np.nanmedian(cond["magnitude"])), "deviation_median": float(np.nanmedian(cond["deviation"])),
            "share_below_the_mean": float((cond["sign"][cond["sign"] >= 0] == 1).mean()) if (cond["sign"] >= 0).any() else float("nan"),
            "firings_by_layer": np.bincount(cond["layer"][cond["layer"] >= 0], minlength=n_layers).tolist(),
            **{field: summary(cond, field, floors[field], n_layers) for field in FIELDS}}
    noise = {}
    roles = ([(pair, "equal_kl") for pair in EQUAL_KL] + [(pair, "equal_count") for pair in EQUAL_COUNT]
             + [(GATE, "gate"), (NOISE, "noise_floor")] + [(pair, "other") for pair in OTHER])
    present = [(pair, role) for pair, role in roles if pair[0] in per and pair[1] in per]
    for (a, b), role in sorted(present, key=lambda item: item[1] != "noise_floor"):       # the noise floor first: the margins need it
        entry = {"a": a, "b": b, "role": role}
        for field in FIELDS:
            entry[field] = contrast(per[a], per[b], field, floors[field], n_layers, draws, detail=field in ("effect", "resample"))
            if role == "noise_floor":
                noise[field] = abs(entry[field]["median"]["difference"])
            topk = f"topk@{b.split('@')[1]}"
            reference = stat("median", per[topk][field], per[topk]["count"], per[topk]["layer"], floors[field]) if topk in per else float("nan")
            margin = max(MARGIN_SHARE * reference, noise.get(field, 0.0))
            entry[field]["margin"] = {"value": margin, "tenth_of_topk_median": MARGIN_SHARE * reference,
                                      "topk_less_m2": noise.get(field), "topk": topk}
            entry[field]["reading"] = {name: read(entry[field][name], margin) for name in ("median", "median_by_count", "median_fixed_layers")}
        out["contrasts"][f"{a} - {b}"] = entry
    out["noise_floor"] = "topk@128 - m2@128" if NOISE[1] in per and NOISE[0] in per else "missing: no m2@128 condition"
    gate = out["contrasts"].get(f"{GATE[0]} - {GATE[1]}")
    if gate is None:
        out["gate"] = {"passed": None, "why": "no shuffled@128 condition"}
    else:
        m = gate["effect"]["median"]
        out["gate"] = {"rule": "shuffled@128 has a lower median effect than method@128", "method": m["a"], "shuffled": m["b"],
                       "difference": m["difference"], "low": m["low"], "high": m["high"],
                       "passed": bool(m["difference"] > 0), "interval_clear_of_zero": bool(m["low"] > 0)}
    return out


def split_arrays(arrays, seed: int) -> dict:
    """``per[condition][field]`` of one seed from the saved arrays (keys ``<seed>|<condition>|<field>``)."""
    per = {}
    for name in arrays:
        bits = name.split("|")
        if len(bits) == 3 and bits[0] == str(seed):
            per.setdefault(bits[1], {})[bits[2]] = np.asarray(arrays[name])
    return per


# ------------------------------------------------------------------------------------------- the measure


def carried_floors(ctx) -> dict | None:
    """On confirmation, the floors of discovery (carried unchanged)."""
    if ctx.split == "discovery":
        return None
    path = C.folder("discovery", "il06", ctx.quick, ctx.out.parent) / "c2_firing_effect.json"
    floor = json.loads(path.read_text())["by_seed"]["42"]["floor"]
    return {field: floor[field] for field in FIELDS}


def run(ctx) -> dict:
    rows = ctx.rows("score")
    floors = carried_floors(ctx)
    out = {"tokens_asked": TOKENS, "token_seed": TOKEN_SEED, "scoring_contexts": int(rows.shape[0]), "positions": int(rows.shape[1]),
           "draws": DRAWS, "by_seed": {}}
    arrays = {}
    for seed in ctx.seeds:
        arms = ctx.arms(seed)
        first = max(arm.first for arm in arms.values())
        chosen = choose_tokens(rows.shape[0], rows.shape[1], first, TOKENS)
        n_layers = next(iter(arms.values())).n_layers
        per, sizes = measure(ctx.model, arms, rows, chosen, say=lambda text: print(f"s{seed}: {text}", flush=True))
        read_ = readings(per, n_layers, floors)
        read_.update({"tokens": int(len(chosen["context"])), "first_position": int(first), "batch_sizes": sorted(set(sizes), reverse=True),
                      "conditions_present": list(arms), "n_layers": int(n_layers)})
        out["by_seed"][str(seed)] = read_
        arrays.update({f"{seed}|context": chosen["context"], f"{seed}|position": chosen["position"], f"{seed}|u": chosen["u"],
                       f"{seed}|partner": np.arange(len(chosen["context"])) ^ 1, f"{seed}|n_layers": np.array(n_layers)})
        for key, cond in per.items():
            for name, values in cond.items():
                arrays[f"{seed}|{key}|{name}"] = values
    out["arrays"] = arrays
    return out
