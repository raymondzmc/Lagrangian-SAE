"""Score a finished neuron-mask run a second way: ``python scripts/check_mask_run.py runs/t3-M-dual-K1848-s42``.

A run's own evaluation applies the mask inside this repository's forward pass
(``lsae.data.fused``). This script applies the same learned thresholds with TransformerLens
hooks on the model's own forward pass, written without that code, and prints both results
on the same contexts. It needs only the run's checkpoint and config, and any token file:
by default the 256-context smoke file, so it runs on a laptop. Those contexts are not the
run's test split; the point is that the two ways agree, not the number itself.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from lsae.build import build_trainable
from lsae.config import RunConfig
from lsae.evaluation.mask import evaluate_mask
from lsae.run import load_model


@torch.no_grad()
def with_hooks(model, state: dict, rows: np.ndarray, batch_contexts: int, first: int) -> dict:
    threshold, scale, baseline = state["threshold"], state["scale"], state["baseline"]
    kl_sum, active_sum, n = 0.0, 0.0, 0
    for start in range(0, len(rows), batch_contexts):
        tokens = torch.from_numpy(rows[start:start + batch_contexts]).long()
        clean = model(tokens).log_softmax(-1)
        kept = []

        def hook(acts, hook):
            layer = hook.layer()
            deviation = acts - baseline[layer]
            keep = deviation.abs() / scale[layer] > threshold[layer]
            kept.append(keep.sum(-1))
            return baseline[layer] + deviation * keep

        hooks = [(f"blocks.{layer}.mlp.hook_post", hook) for layer in range(model.cfg.n_layers)]
        masked = model.run_with_hooks(tokens, fwd_hooks=hooks).log_softmax(-1)
        kl = (clean.exp() * (clean - masked)).sum(-1)[:, first:]
        kl_sum += kl.sum().item()
        active_sum += torch.stack(kept).sum(0)[:, first:].sum().item()
        n += kl.numel()
    return {"kl": kl_sum / n, "active": active_sum / n, "tokens": n}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--tokens", type=Path, default=Path("data/tokens/openwebtext-gpt2-s42-smoke.npy"))
    parser.add_argument("--contexts", type=int, default=8)
    parser.add_argument("--first-row", type=int, default=0, help="where in the token file to start, e.g. the test split's first row")
    parser.add_argument("--batch-contexts", type=int, default=4)
    args = parser.parse_args()
    cfg = RunConfig.model_validate(yaml.safe_load((args.run_dir / "config.yaml").read_text()))
    if cfg.trainable.kind != "neuron_mask" or cfg.trainable.mask.kind != "threshold":
        raise SystemExit("this check is for runs with learned thresholds")
    rows = np.array(np.load(args.tokens, mmap_mode="r")[args.first_row: args.first_row + args.contexts])
    model = load_model(cfg.model.name, "cpu")
    state = torch.load(args.run_dir / "checkpoint.pt", map_location="cpu", weights_only=True)["trainable"]
    first = 1 if cfg.data.drop_first_position else 0
    mask = build_trainable(cfg, model)
    mask.load_state_dict(state)
    own = evaluate_mask(model, mask, rows, args.batch_contexts, cfg.data.drop_first_position, "cpu")
    other = with_hooks(model, state, rows, args.batch_contexts, first)
    print(f"{args.run_dir.name}, {own['tokens']} tokens of {args.tokens.name}")
    print(f"  this repository's pass:     KL {own['kl']:.6f}, active neurons {own['active']:.3f}")
    print(f"  TransformerLens with hooks: KL {other['kl']:.6f}, active neurons {other['active']:.3f}")
    print(f"  relative difference in KL {abs(own['kl'] - other['kl']) / other['kl']:.2e}")


if __name__ == "__main__":
    main()
