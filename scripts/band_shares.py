"""How evenly a fitted band mask keeps its neurons (published baselines, 13 Dec; the brief's check of M3 at full size):

    python scripts/band_shares.py runs/il06-band-alone-K1792-s42 ...

For each run: on its own calibration contexts and the unmodified model, every neuron's kept share of tokens over
the share asked for (five quantiles over all neurons), the number of neurons more than 5% away from it, by layer,
and each layer's count. A neuron falls short when many of its calibration values are equal at an edge of its
band: a value on an edge counts as inside. Written to ``band-shares.json`` in the run's folder.
"""

import argparse
import json
from pathlib import Path

import torch

from lsae.data.activations import TokenSource
from lsae.data.fused import forward
from lsae.data.tokens import context_order
from lsae.run import load_run


@torch.no_grad()
def shares(run: Path, model=None) -> tuple[dict, object]:
    cfg, store, model, mask = load_run(run, model)
    if cfg.trainable.mask.kind != "band":
        raise SystemExit(f"{run.name} is not a band mask")
    rows = store.train_rows(cfg.data)
    order = context_order(rows.shape[0], cfg.data.order_seed)
    n, size = cfg.trainable.calibration_contexts, cfg.data.batch_contexts
    batches = list(TokenSource(rows, size, cfg.run.device, order=order[:n - n % size]))
    if n % size:
        batches += list(TokenSource(rows, n % size, cfg.run.device, order=order[n - n % size:n]))
    asked = cfg.trainable.mask.initial_active / (mask.n_layers * mask.n_neurons)
    ratio, counts, outside, equal_edges = [], [], [], []
    for layer in range(mask.n_layers):
        acts = torch.cat([forward(model, tokens, capture={(layer, "mlp_post")}, logits=False).captured[layer, "mlp_post"][:, mask.first:].flatten(0, 1)
                          for tokens in batches])
        keep = (acts < mask.band_low[layer]) | (acts > mask.band_high[layer])
        rate = keep.float().mean(0)
        ratio.append((rate / asked).cpu())
        counts.append(float(rate.sum()))
        outside.append(int(((rate / asked - 1).abs() > 0.05).sum()))
        equal_edges.append(int(((acts == mask.band_low[layer]).any(0) | (acts == mask.band_high[layer]).any(0)).sum()))
    every = torch.cat(ratio)
    q = torch.quantile(every, torch.tensor([0.0, 0.01, 0.5, 0.99, 1.0]))
    out = {"run": run.name, "calibration_contexts": n, "tokens": sum(b.shape[0] * (b.shape[1] - mask.first) for b in batches),
           "share_asked": asked, "kept_share_over_asked": dict(zip(("min", "p1", "median", "p99", "max"), q.tolist())),
           "neurons": int(every.numel()), "neurons_more_than_5pct_off": int(((every - 1).abs() > 0.05).sum()),
           "neurons_more_than_5pct_off_by_layer": outside, "neurons_with_a_value_on_an_edge_by_layer": equal_edges,
           "count_by_layer": counts}
    (run / "band-shares.json").write_text(json.dumps(out) + "\n")
    return out, model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    model = None
    for run in args.runs:
        out, model = shares(run, model)
        print(json.dumps({k: out[k] for k in ("run", "kept_share_over_asked", "neurons_more_than_5pct_off", "neurons")}), flush=True)


if __name__ == "__main__":
    main()
