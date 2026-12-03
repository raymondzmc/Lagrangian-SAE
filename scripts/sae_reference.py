"""Qwen-Scope SAEs as released, one site at a time, as a reference (fixed-KL task of 3 Dec, step 3b):

    python scripts/sae_reference.py --out runs/fixedkl-qwenscope-qwen3-1.7b-base [--quick]

The SAEs (``Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50`` and ``..._L0_100``) were trained on ``Qwen/Qwen3-1.7B-Base``,
not the post-trained checkpoint our arms use, so they are run on Base and compared with Base ("across checkpoints").
Each replaces the residual stream after one decoder layer (the output of ``model.model.layers[n]``, their hook point)
by its reconstruction, with no error term, exactly as the repositories' README encodes: top-k of
``x W_enc^T + b_enc`` (values kept as they are), then ``W_dec`` and ``b_dec``. Layers 7, 14 and 21 of 28 (25%, 50%
and 75% depth). Measured on the improvement loop's test rows (41,000 to 43,000 of the OpenWebText token file, the
same tokenizer): KL from Base to the patched model, loss increase, top-1 agreement and the measured number of
non-zero features a token, the first position of each context not scored. A reference only: it replaces one site,
our arms replace every MLP.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from lsae.data.tokens import TokenStore
from lsae.training.runlog import environment

BASE = "Qwen/Qwen3-1.7B-Base"
REPOS = {50: "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50", 100: "Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_100"}
LAYERS = (7, 14, 21)
TOKEN_FILE = "data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy"
TEST_ROWS = (41000, 43000)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM

    device = args.device
    started = time.time()
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.float32).to(device).eval()
    saes = {}
    for k, repo in REPOS.items():
        for layer in LAYERS:
            sae = torch.load(hf_hub_download(repo, f"layer{layer}.sae.pt"), map_location=device)
            saes[k, layer] = {name: sae[name].float() for name in ("W_enc", "W_dec", "b_enc", "b_dec")}
    rows = TokenStore(TOKEN_FILE).rows(TEST_ROWS)
    if args.quick:
        rows = rows[:args.batch * 2]
    sums = {key: {"kl": 0.0, "agree": 0.0, "ce": 0.0, "active": 0.0} for key in saes}
    ce_clean, n_tokens, n_loss = 0.0, 0, 0
    current = {}

    def hook_at(layer: int):
        def hook(module, inputs, output):
            if current.get("layer") != layer:     # only the site being measured is patched
                return output
            return patch(output)
        return hook

    def patch(output):
        h = output[0] if isinstance(output, tuple) else output
        s = current["sae"]
        pre = h.float() @ s["W_enc"].T + s["b_enc"]
        top = pre.topk(current["k"], dim=-1)
        acts = torch.zeros_like(pre).scatter_(-1, top.indices, top.values)
        current["active"] = (acts != 0).sum(-1)
        recon = (acts @ s["W_dec"].T + s["b_dec"]).to(h.dtype)
        return (recon, *output[1:]) if isinstance(output, tuple) else recon

    handles = [model.model.layers[layer].register_forward_hook(hook_at(layer)) for layer in LAYERS]
    try:
        with torch.no_grad():
            for start in range(0, rows.shape[0] - args.batch + 1, args.batch):
                tokens = torch.from_numpy(np.array(rows[start:start + args.batch], dtype=np.int64)).to(device)
                current.clear()
                clean = model(tokens).logits.float().log_softmax(-1)
                target = tokens[:, 1:].unsqueeze(-1)
                ce_clean += -clean[:, :-1].gather(-1, target).squeeze(-1)[:, 1:].sum().item()
                n_tokens += tokens.shape[0] * (tokens.shape[1] - 1)
                n_loss += tokens.shape[0] * (tokens.shape[1] - 2)
                for (k, layer), sae in saes.items():
                    current.clear()
                    current.update({"sae": sae, "k": k, "layer": layer})
                    patched = model(tokens).logits.float().log_softmax(-1)
                    s = sums[k, layer]
                    s["kl"] += (clean.exp() * (clean - patched)).sum(-1)[:, 1:].sum().item()
                    s["agree"] += (clean.argmax(-1) == patched.argmax(-1))[:, 1:].sum().item()
                    s["ce"] += -patched[:, :-1].gather(-1, target).squeeze(-1)[:, 1:].sum().item()
                    s["active"] += current["active"][:, 1:].sum().item()
    finally:
        for h in handles:
            h.remove()
    results = []
    for (k, layer), s in sums.items():
        results.append({"repository": REPOS[k], "k": k, "layer": layer, "depth": layer / model.config.num_hidden_layers,
                        "kl": s["kl"] / n_tokens, "top1_agreement": s["agree"] / n_tokens, "ce_clean": ce_clean / n_loss,
                        "ce_replaced": s["ce"] / n_loss, "ce_delta": (s["ce"] - ce_clean) / n_loss, "active": s["active"] / n_tokens,
                        "features": int(saes[k, layer]["b_enc"].numel())})
        print(f"k {k} layer {layer}: KL {results[-1]['kl']:.4f}, loss increase {results[-1]['ce_delta']:.4f}, "
              f"active {results[-1]['active']:.1f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{'quick-' if args.quick else ''}sae.json"
    (args.out / name).write_text(json.dumps({"model": BASE, "checkpoint_note": "across checkpoints: the SAEs were trained on Base",
                                             "test_rows": list(TEST_ROWS), "contexts": int(rows.shape[0]), "tokens": n_tokens,
                                             "results": results, "seconds": time.time() - started,
                                             "environment": environment(device)}) + "\n")
    print(f"written {args.out / name}", flush=True)


if __name__ == "__main__":
    main()
