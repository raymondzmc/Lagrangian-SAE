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
    return int(matched.target_l0) if matched is not None else int(cfg.trainable.activation.k)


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
