"""Diagnostic for the transcoders' all-layers number (fixed-KL task of 3 Dec, step 3a): KL, loss increase and top-1
agreement with ONE layer's MLP replaced by its transcoder (no error term), every other MLP left as it is, for each
layer in turn, on the first test contexts.

    python scripts/transcoder_single_layer.py --model Qwen/Qwen3-0.6B --transcoders mwhanna/qwen3-0.6b-transcoders-lowl0 --out runs/fixedkl-transcoders-qwen3-0.6b

Writes ``single-layer.json`` beside the transcoders' ``behaviour.json``. The model is loaded as circuit-tracer loads
it (norms not folded), and a transcoder reads the MLP's input after the norm's weight, as in ``behaviour.Transcoders``.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lsae.data.fused import forward
from lsae.data.tokens import TokenStore
from lsae.experiments import behaviour as B
from lsae.training.runlog import environment

TOKEN_FILE = "data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy"
TEST_ROWS = (41000, 43000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--transcoders", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--contexts", type=int, default=64)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--prepend-bos", action="store_true", help="put <|endoftext|> (151643) before every context; the same original tokens are scored")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from transformer_lens import HookedTransformer

    started = time.time()
    device = args.device
    model = HookedTransformer.from_pretrained(args.model, device=device, fold_ln=False, center_writing_weights=False, center_unembed=False)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    bos = 151643 if args.prepend_bos else None
    rows = B.with_bos(TokenStore(TOKEN_FILE).rows(TEST_ROWS)[:args.contexts], bos)
    lead = 2 if bos is not None else 1      # positions left out: the BOS too, when there is one
    n_layers = model.cfg.n_layers
    out = []
    for layer in range(n_layers):
        weights = [None] * n_layers
        weights[layer] = B.load_transcoders(args.transcoders, n_layers, device, layers=[layer])[0]
        arm = B.Transcoders(model, weights)
        kl = agree = ce = ce_clean = 0.0
        n = n_loss = 0
        with torch.no_grad():
            for start in range(0, rows.shape[0], args.batch):
                tokens = torch.from_numpy(np.array(rows[start:start + args.batch], dtype=np.int64)).to(device)
                clean = forward(model, tokens).logits.log_softmax(-1)

                def replace(index, normalized, written):
                    return arm.encode_decode(index, arm.mlp_input(index, normalized))[0] if index == layer else written

                patched = forward(model, tokens, mlp_out=replace).logits.float().log_softmax(-1)
                kl += (clean.exp() * (clean - patched)).sum(-1)[:, lead:].sum().item()
                agree += (clean.argmax(-1) == patched.argmax(-1))[:, lead:].sum().item()
                target = tokens[:, 1:].unsqueeze(-1)
                ce_clean += -clean[:, :-1].gather(-1, target).squeeze(-1)[:, lead:].sum().item()
                ce += -patched[:, :-1].gather(-1, target).squeeze(-1)[:, lead:].sum().item()
                n += tokens.shape[0] * (tokens.shape[1] - lead)
                n_loss += tokens.shape[0] * (tokens.shape[1] - 1 - lead)
        out.append({"layer": layer, "kl": kl / n, "top1_agreement": agree / n, "ce_delta": (ce - ce_clean) / n_loss})
        print(f"layer {layer}: KL {out[-1]['kl']:.4f}, loss increase {out[-1]['ce_delta']:.4f}", flush=True)
        del weights, arm
        torch.cuda.empty_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    name = "bos-single-layer.json" if bos is not None else "single-layer.json"
    (args.out / name).write_text(json.dumps({"model": args.model, "repository": args.transcoders, "contexts": args.contexts, "bos": bos,
                                                            "layers": out, "seconds": time.time() - started,
                                                            "environment": environment(device)}) + "\n")
    print(f"written {args.out / name}", flush=True)


if __name__ == "__main__":
    main()
