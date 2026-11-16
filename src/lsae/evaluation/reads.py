"""Reads of a trained dictionary that need no training (plan of 2026-11-14, stage 1 and component E).

- ``gate_statistics``: over held-out batches of one size, the smallest value BatchTopK would keep (its
  mean and spread) and the elasticity of the count to the threshold, at that cut and at the gate the
  dictionary uses at inference.
- ``price_per_latent``: h_i = the mean, over the tokens where latent i fires, of (d_i . grad_x CE)^2, with
  d_i the latent's unit decoder direction and the gradient that of the context's summed next-token loss with
  respect to the model's own activation at the site. The last position is left out: no loss follows it, so
  its gradient is exactly zero. The first is left out where training left it out.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from lsae.config import SiteSection
from lsae.trainables.dictionary import elasticity


@torch.no_grad()
def gate_statistics(dictionary, batches: list[torch.Tensor], k: int, probe: float = 1.05) -> dict:
    """``batches`` are the site's activations, one [tokens, width] tensor per batch, all of one size."""
    gate = dictionary.inference_gate()
    cuts, at_cut, at_gate, kept = [], [], [], 0.0
    for x in batches:
        z = dictionary._pre(x)
        r = torch.relu(z)
        cut = float(r.flatten().topk(k * r.shape[0], sorted=False).values.min())
        cuts.append(cut)
        at_cut.append(elasticity(r, cut, probe))
        at_gate.append(elasticity(z, gate, probe))
        kept += float((z > gate).to(z.dtype).sum())
    cuts = torch.tensor(cuts, dtype=torch.float64)
    return {
        "batches": len(batches), "tokens_per_batch": batches[0].shape[0],
        "cut_mean": float(cuts.mean()), "cut_cv": float(cuts.std() / cuts.mean()), "cut_log_sd": float(cuts.log().std()),
        "elasticity_at_cut": _mean(at_cut), "elasticity_at_gate": _mean(at_gate),
        "gate": float(gate.mean()), "l0_at_gate": kept / sum(x.shape[0] for x in batches),
    }


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def ce_gradient(model, tokens: torch.Tensor, hook: str, first: int) -> torch.Tensor:
    """Gradient of the summed next-token loss (positions from ``first`` on) with respect to the activation at
    ``hook``, [contexts, positions, width]. The model's weights are not touched."""
    kept = {}

    def leaf(value, hook):
        kept["x"] = value.detach().requires_grad_(True)
        return kept["x"]

    with torch.enable_grad():
        loss = model.run_with_hooks(tokens, return_type="loss", loss_per_token=True, fwd_hooks=[(hook, leaf)])
        loss[:, first:].sum().backward()
    return kept["x"].grad.detach()


def price_per_latent(model, reconstructor, directions: torch.Tensor, tokens: np.ndarray, site: SiteSection,
                     batch_contexts: int, drop_first_position: bool, device: str, min_fires: int = 10) -> dict:
    """Per latent: price (None unless it fired ``min_fires`` times), firing rate and mean activation where it
    fires; and over the live latents the 10th, 50th and 90th percentiles of the price, their ratio, and its rank
    correlation with the other two."""
    from lsae.data.activations import read_site

    first = 1 if drop_first_position else 0
    n = directions.shape[0]
    squared = torch.zeros(n, dtype=torch.float64)
    fires = torch.zeros(n, dtype=torch.float64)
    activation = torch.zeros(n, dtype=torch.float64)
    n_tokens = 0
    for start in range(0, tokens.shape[0] - batch_contexts + 1, batch_contexts):
        batch = torch.from_numpy(np.array(tokens[start:start + batch_contexts], dtype=np.int64)).to(device)
        gradient = ce_gradient(model, batch, site.target, first)[:, first:-1]
        with torch.no_grad():
            x_in, _ = read_site(model, site, batch)
            x = x_in[:, first:-1]
            _, acts = reconstructor.reconstruct(x.reshape(-1, x.shape[-1]))
            fired = (acts != 0).to(gradient.dtype)
            along = gradient.reshape(-1, gradient.shape[-1]) @ directions.to(gradient.dtype).T
            squared += (along.pow(2) * fired).sum(0).double().cpu()
            fires += fired.sum(0).double().cpu()
            activation += acts.sum(0).double().cpu()
            n_tokens += acts.shape[0]
    live = fires >= min_fires
    price = squared / fires.clamp(min=1)
    out = {
        "tokens": n_tokens, "latents": n, "live": int(live.sum()), "min_fires": min_fires,
        "price": [float(p) if ok else None for p, ok in zip(price, live)],
        "firing_rate": (fires / n_tokens).tolist(),
        "mean_activation": [float(a / f) if f > 0 else None for a, f in zip(activation, fires)],
    }
    if int(live.sum()) >= 2:
        values = price[live].numpy()
        p10, p50, p90 = (float(np.percentile(values, q)) for q in (10, 50, 90))
        out.update({"p10": p10, "p50": p50, "p90": p90, "p90_over_p10": p90 / p10,
                    "rank_correlation_with_firing_rate": rank_correlation(values, (fires / n_tokens)[live].numpy()),
                    "rank_correlation_with_mean_activation": rank_correlation(values, (activation / fires.clamp(min=1))[live].numpy())})
    return out


def rank_correlation(a, b) -> float:
    """Spearman's coefficient; ties are ranked in the order they come, which is exact when there are none."""
    def ranks(values):
        order = np.argsort(np.asarray(values, dtype=np.float64), kind="stable")
        out = np.empty(len(order))
        out[order] = np.arange(len(order))
        return out

    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / math.sqrt((ra * ra).sum() * (rb * rb).sum()))


# --------------------------------------------------------------------------- from a finished run's checkpoint


def _budget(cfg) -> int:
    matched = cfg.eval.matched
    if matched is not None:
        return int(matched.target_l0)
    activation = cfg.trainable.activation
    return int(activation.k) if hasattr(activation, "k") else int(cfg.objective.terms[0].target)


def read_gate(run_dir, model=None, batch_sizes=(8, 32, 128), max_batches: int = 60, split: str = "val") -> dict:
    """``gate_statistics`` of a finished run at several batch sizes, on the first rows of its ``split``; written to
    ``read-gate.json`` in the run's directory."""
    from lsae.data.activations import read_site
    from lsae.run import load_run

    cfg, store, model, dictionary = load_run(run_dir, model)
    first = 1 if cfg.data.drop_first_position else 0
    rows = store.rows(getattr(cfg.data, split))
    out = {"run": cfg.run.name, "k": _budget(cfg), "split": split, "by_batch_contexts": {}}
    for contexts in batch_sizes:
        batches = []
        for start in list(range(0, rows.shape[0] - contexts + 1, contexts))[:max_batches]:
            tokens = torch.from_numpy(np.array(rows[start:start + contexts], dtype=np.int64)).to(cfg.run.device)
            x_in, _ = read_site(model, cfg.site, tokens)
            batches.append(x_in[:, first:].reshape(-1, x_in.shape[-1]))
        out["by_batch_contexts"][str(contexts)] = gate_statistics(dictionary, batches, out["k"])
    (Path(run_dir) / "read-gate.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def read_price(run_dir, model, tokens: np.ndarray, min_fires: int = 10, rows_named: str = "") -> dict:
    """``price_per_latent`` of a finished run on ``tokens``; written to ``read-price.json`` in the run's directory."""
    from lsae.run import load_run

    cfg, _, model, dictionary = load_run(run_dir, model)
    with torch.no_grad():
        directions = dictionary._rows().detach()
    out = {"run": cfg.run.name, "k": _budget(cfg), "rows": rows_named,
           **price_per_latent(model, dictionary, directions, tokens, cfg.site, cfg.eval.batch_contexts,
                              cfg.data.drop_first_position, cfg.run.device, min_fires)}
    (Path(run_dir) / "read-price.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def rescore_averaged(run_dir, model=None, share: float = 0.05) -> dict:
    """Score a finished global-threshold run at the threshold that ships: the geometric mean of the threshold over
    the last ``share`` of its steps, taken from its per-step log (the value each step left). The run's evaluation
    is repeated with that threshold and written to ``final.json`` as ``eval_averaged``, beside the first one."""
    from lsae.run import _evaluate, load_run

    run_dir = Path(run_dir)
    cfg, store, model, dictionary = load_run(run_dir, model)
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    steps = cfg.n_steps
    if [row["step"] for row in rows] != list(range(steps)):
        raise ValueError(f"{run_dir.name} did not log every step; its threshold's mean over the last steps cannot be taken")
    start = steps - round(share * steps)
    mean = sum(math.log(row["global_threshold"]) for row in rows[start:]) / (steps - start)
    last = float(dictionary.global_threshold)
    dictionary.gate_scale = math.exp(mean) / last
    try:
        scored = _evaluate(cfg, model, dictionary, store)
    finally:
        dictionary.gate_scale = 1.0
    final = json.loads((run_dir / "final.json").read_text())
    final["eval_averaged"] = scored
    final["averaged"] = {"share": share, "from_step": start, "steps": steps - start, "threshold": math.exp(mean), "last_threshold": last}
    (run_dir / "final.json").write_text(json.dumps(final, indent=2) + "\n")
    return scored


# --------------------------------------------------------------------------- dead latents (plan of 2026-11-16)


@torch.no_grad()
def firing_statistics(model, reconstructor, tokens: np.ndarray, site: SiteSection, batch_contexts: int,
                      drop_first_position: bool, device: str) -> dict:
    """Per latent, over ``tokens``: how often it fires and the sum of its activations; and the tokens read."""
    from lsae.data.activations import read_site

    first = 1 if drop_first_position else 0
    fires = activation = None
    n_tokens = 0
    for start in range(0, tokens.shape[0] - batch_contexts + 1, batch_contexts):
        batch = torch.from_numpy(np.array(tokens[start:start + batch_contexts], dtype=np.int64)).to(device)
        x_in, _ = read_site(model, site, batch)
        _, acts = reconstructor.reconstruct(x_in[:, first:].reshape(-1, x_in.shape[-1]))
        fired, summed = (acts != 0).sum(0).double().cpu(), acts.sum(0).double().cpu()
        fires, activation = (fired, summed) if fires is None else (fires + fired, activation + summed)
        n_tokens += acts.shape[0]
    return {"fires": fires, "activation": activation, "tokens": n_tokens}


def _by_rate_decade(rate: torch.Tensor, columns: dict[str, torch.Tensor]) -> list[dict]:
    """Latents that fired, grouped by the decade of their firing rate, with the median of each column."""
    rows = []
    fired = rate > 0
    decade = torch.floor(torch.log10(rate.clamp(min=1e-30)))
    for low in sorted({int(d) for d in decade[fired].tolist()}):
        members = fired & (decade == low)
        rows.append({"log10_rate": [low, low + 1], "latents": int(members.sum()),
                     **{name: float(values[members].median()) for name, values in columns.items()}})
    return rows


def read_dead(run_dir, model, tokens: np.ndarray, rows_named: str = "", silent_tokens: int = 10_000_000) -> dict:
    """A finished run's dead latents three ways, its validation score and, where it has a threshold per latent, the
    thresholds against the firing rates; written to ``read-dead.json`` in the run's directory.

    Everything is read at the run's matched count (the gate scale its ``final.json`` records; 1 if none).
    - ``val``: explained variance on every validation row (what the pilots of the plan are chosen by).
    - ``eval_never_fired``: the share that never fired on the run's evaluation tokens, as ``final.json`` has it.
    - ``held_out``: the share that never fires on ``tokens``, and the latents that do by decade of firing rate.
    - ``training``: the share silent for ``silent_tokens`` at the end of training, and for the run's own window.
    """
    from lsae.evaluation.metrics import evaluate
    from lsae.run import load_run

    run_dir = Path(run_dir)
    cfg, store, model, dictionary = load_run(run_dir, model)
    final = json.loads((run_dir / "final.json").read_text())
    scored = final.get("eval_matched", final["eval"])
    aux = cfg.trainable.aux
    out = {"run": cfg.run.name, "k": _budget(cfg), "gate_scale": float(scored.get("gate_scale", 1.0)),
           "aux": None if aux is None else {"dead_tokens": aux.dead_tokens, "coefficient": aux.coefficient},
           "eval_never_fired": scored["dead_frac"]}
    dictionary.gate_scale = out["gate_scale"]
    try:
        val_rows = store.rows(cfg.data.val)
        val = evaluate(model, dictionary, val_rows, cfg.site, cfg.eval.batch_contexts, cfg.data.drop_first_position,
                       False, cfg.run.device)
        stats = firing_statistics(model, dictionary, tokens, cfg.site, cfg.eval.batch_contexts,
                                  cfg.data.drop_first_position, cfg.run.device)
    finally:
        dictionary.gate_scale = 1.0
    out["val"] = {"contexts": int(val_rows.shape[0]), "l0": val["l0"], "explained_variance": val["explained_variance"]}
    rate = stats["fires"] / stats["tokens"]
    mean_activation = stats["activation"] / stats["fires"].clamp(min=1)
    out["held_out"] = {"rows": rows_named, "tokens": stats["tokens"], "l0": float(stats["fires"].sum() / stats["tokens"]),
                       "never_fired": float((rate == 0).double().mean()), "by_rate_decade": _by_rate_decade(rate, {})}
    silent = dictionary.tokens_since_fired.cpu()
    own = aux.dead_tokens if aux is not None else None
    out["training"] = {"silent_tokens": silent_tokens, "silent": float((silent >= silent_tokens).double().mean()),
                       "own_window": own, "silent_own_window": None if own is None else float((silent >= own).double().mean())}
    if cfg.trainable.activation.kind == "jumprelu":
        threshold = dictionary.threshold.detach().double().cpu()
        fired = rate > 0
        relative = threshold / mean_activation.clamp(min=1e-30)
        out["thresholds"] = {
            "rank_correlation_with_firing_rate": rank_correlation(threshold[fired].numpy(), rate[fired].numpy()),
            "rank_correlation_of_threshold_over_mean_activation_with_firing_rate": rank_correlation(relative[fired].numpy(), rate[fired].numpy()),
            "median_of_never_fired": float(threshold[~fired].median()) if bool((~fired).any()) else None,
            "by_rate_decade": _by_rate_decade(rate, {"median_threshold": threshold, "median_threshold_over_mean_activation": relative}),
        }
    (run_dir / "read-dead.json").write_text(json.dumps(out, indent=2) + "\n")
    return out
