"""Task behaviour and per-token analysis of a model whose MLPs are all replaced (fixed-KL task of 3 Dec, steps 3 and 5).

A "replacement" is anything that gives logits and, per token, the number of active units: a trained neuron mask
(with its trained correction), a set of public transcoders (``Transcoders``), released cross-layer transcoders
(``CrossLayerTranscoders``; published baselines, 13 Dec), or the unmodified model itself. Each is measured against
the unmodified model on

- the test rows of the token file (KL, loss increase, top-1 agreement; per token the 50th, 90th and 99th
  percentiles of KL and the share of top-1 agreement, overall and by decile of the count the token received);
- a second text no arm trained on (WikiText-103 test);
- ARC-Easy, HellaSwag and MMLU: accuracy and agreement with the unmodified model's answers;
- MIB's IOI and MCQA: the mean logit difference (clean answer less the counterfactual's) as a share of the
  unmodified model's.

Data come from ``data/behaviour`` (``scripts/prepare_behaviour_data.py``). The first position of each test or
second-text context is replaced like the rest but not scored, as in training and scoring.
"""

import json
import math
from pathlib import Path

import numpy as np
import torch

from lsae.data.fused import forward

PERCENTILES = (50, 90, 99)


# ------------------------------------------------------------------------------------------- replacements


class Unmodified:
    name = "unmodified"

    def __init__(self, model):
        self.model = model

    @torch.no_grad()
    def run(self, tokens: torch.Tensor):
        return forward(self.model, tokens).logits, None


class MaskArm:
    """A trained neuron mask, scored at its budget: ``gate_scale`` solved beforehand (``solve_mask_scale``)."""

    def __init__(self, mask):
        self.mask = mask

    @torch.no_grad()
    def run(self, tokens: torch.Tensor):
        logits, counts = self.mask.masked_logits(tokens)
        return logits, counts.sum(-1).float()


class Transcoders:
    """Per-layer transcoders replacing every MLP at once, error term off: each layer's MLP output is
    ``relu(x W_enc^T + b_enc) W_dec + b_dec`` of the MLP's input ``x``. ``x`` is what circuit-tracer feeds them,
    the block's second norm with its weight applied (circuit-tracer loads the model with ``fold_ln=False``); the
    model given here must be loaded the same way. ``weights[layer]`` holds W_enc [features, d], W_dec [features, d],
    b_enc, b_dec; the activation is a ReLU, as circuit-tracer applies to a file with no threshold."""

    chunk = 2048   # tokens a matmul; the features of 2,048 tokens in bfloat16 are 0.7 GB at width 163,840

    def __init__(self, model, weights: list[dict], first: int = 1):
        self.model, self.weights, self.first = model, weights, first
        self.n_layers = len(weights)
        self.reset()

    def reset(self) -> None:
        """Start the per-layer count over (summed over the scored positions of every pass since)."""
        self.layer_sum, self.layer_tokens = torch.zeros(self.n_layers, dtype=torch.float64), 0

    def encode_decode(self, layer: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        w = self.weights[layer]
        flat = x.reshape(-1, x.shape[-1]).to(w["W_enc"].dtype)
        outs, counts = [], []
        for start in range(0, flat.shape[0], self.chunk):
            acts = torch.relu(flat[start:start + self.chunk] @ w["W_enc"].T + w["b_enc"])
            counts.append((acts > 0).sum(-1))
            outs.append(acts @ w["W_dec"] + w["b_dec"])
        return torch.cat(outs).float().view(*x.shape[:-1], -1), torch.cat(counts).view(x.shape[:-1])

    def mlp_input(self, layer: int, normalized: torch.Tensor) -> torch.Tensor:
        return normalized * self.model.blocks[layer].ln2.w.float()

    @torch.no_grad()
    def run(self, tokens: torch.Tensor):
        counts = {}

        def replace(layer: int, normalized: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
            out, count = self.encode_decode(layer, self.mlp_input(layer, normalized))
            counts[layer] = count
            return out

        logits = forward(self.model, tokens, mlp_out=replace).logits
        per_layer = torch.stack([counts[layer] for layer in range(self.n_layers)], dim=-1).float()
        self.layer_sum += per_layer[:, self.first:].sum((0, 1)).double().cpu()
        self.layer_tokens += per_layer[:, self.first:].shape[0] * per_layer[:, self.first:].shape[1]
        return logits, per_layer.sum(-1)

    @torch.no_grad()
    def single_layer_fvu(self, tokens: torch.Tensor, first: int) -> list[tuple[float, float]]:
        """Each layer's (squared error, squared deviation from the mean output) with that layer alone replaced, on
        the unmodified model's MLP input, summed over the scored tokens."""
        points = {(layer, p) for layer in range(self.n_layers) for p in ("ln2_normalized", "mlp_out")}
        cap = forward(self.model, tokens, capture=points, logits=False).captured
        out = []
        for layer in range(self.n_layers):
            target = cap[layer, "mlp_out"][:, first:]
            recon, _ = self.encode_decode(layer, self.mlp_input(layer, cap[layer, "ln2_normalized"]))
            out.append((float((recon[:, first:] - target).pow(2).sum()), float((target - target.mean((0, 1))).pow(2).sum())))
        return out


def load_transcoders(repo: str, n_layers: int, device: str, dtype=torch.bfloat16, layers: list[int] | None = None) -> list[dict]:
    """Every layer's transcoder (or only ``layers``, in that order)."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    weights = []
    for layer in (range(n_layers) if layers is None else layers):
        path = hf_hub_download(repo, f"layer_{layer}.safetensors")
        state = load_file(path, device="cpu")
        if set(state) != {"W_enc", "W_dec", "b_enc", "b_dec"}:
            raise ValueError(f"{repo} layer {layer} holds {sorted(state)}; expected W_enc, W_dec, b_enc, b_dec only")
        weights.append({k: v.to(device=device, dtype=dtype) for k, v in state.items()})
    return weights


class CrossLayerTranscoders(Transcoders):
    """Cross-layer transcoders in circuit-tracer's format replacing every MLP at once (published baselines, 13 Dec;
    the format is read from circuit-tracer's ``transcoder/cross_layer_transcoder.py`` at commit 61bb62f). Layer
    ``l``'s features read that layer's MLP input ``x_l`` in the replaced model, ``pre = x_l W_enc_l^T + b_enc_l``,
    and are ``pre`` where ``pre > threshold_l`` and zero elsewhere (a ReLU for a file with no thresholds). What
    replaces the output of MLP ``L`` is ``sum over l <= L of features_l W_dec_l[:, L - l] + b_dec_L``. ``x`` is the
    block's second norm with its weight applied, as for ``Transcoders``; the model is loaded the same way.
    ``weights[l]`` holds W_enc [features, d], b_enc, b_dec, threshold (or None) and W_dec [features, layers - l, d].

    ``run(tokens, error=True)`` adds each layer's error term: what the unmodified model's MLP writes less the
    reconstruction from the unmodified model's own inputs. The replaced model's inputs are then the unmodified
    model's at every layer, and its output must be the unmodified model's up to rounding: the check that the
    hooks, shapes and layer order are right."""

    def encode(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        w = self.weights[layer]
        pre = x.to(w["W_enc"].dtype) @ w["W_enc"].T + w["b_enc"]
        return pre * (pre > w["threshold"]) if w["threshold"] is not None else torch.relu(pre)

    def _reconstruct(self, layer: int, x: torch.Tensor, pending: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Layer ``layer``'s features on ``x`` [tokens, d] added, through its decoders, to what every layer from it
        on will write (``pending`` [tokens, layers, d]); returns what this layer writes and its count per token."""
        w = self.weights[layer]
        decoders = w["W_dec"].flatten(1)                       # [features, (layers - layer) * d]
        counts = []
        for start in range(0, x.shape[0], self.chunk):
            acts = self.encode(layer, x[start:start + self.chunk])
            counts.append((acts != 0).sum(-1))
            pending[start:start + self.chunk, layer:] += (acts @ decoders).float().view(acts.shape[0], -1, pending.shape[-1])
        return pending[:, layer] + w["b_dec"].float(), torch.cat(counts)

    @torch.no_grad()
    def clean_reconstruction(self, tokens: torch.Tensor) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """On the unmodified model's own MLP inputs: its MLP outputs (captured), every layer's reconstruction
        [contexts, positions, layers, d] and every layer's count [contexts, positions, layers]."""
        points = {(layer, p) for layer in range(self.n_layers) for p in ("ln2_normalized", "mlp_out")}
        cap = forward(self.model, tokens, capture=points, logits=False).captured
        n = tokens.shape[0] * tokens.shape[1]
        d = cap[0, "mlp_out"].shape[-1]
        pending = torch.zeros(n, self.n_layers, d, device=tokens.device)
        recon, counts = [], []
        for layer in range(self.n_layers):
            out, count = self._reconstruct(layer, self.mlp_input(layer, cap[layer, "ln2_normalized"]).reshape(n, d), pending)
            recon.append(out.view(*tokens.shape, d))
            counts.append(count.view(tokens.shape))
        return cap, torch.stack(recon, dim=2), torch.stack(counts, dim=-1)

    @torch.no_grad()
    def run(self, tokens: torch.Tensor, error: bool = False):
        n = tokens.shape[0] * tokens.shape[1]
        errors = None
        if error:
            cap, recon, _ = self.clean_reconstruction(tokens)
            errors = [cap[layer, "mlp_out"].float() - recon[:, :, layer] for layer in range(self.n_layers)]
            del cap, recon
        state = {}
        counts = {}

        def replace(layer: int, normalized: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
            if "pending" not in state:
                state["pending"] = torch.zeros(n, self.n_layers, written.shape[-1], device=written.device)
            x = self.mlp_input(layer, normalized).reshape(n, -1)
            out, count = self._reconstruct(layer, x, state["pending"])
            counts[layer] = count.view(tokens.shape)
            out = out.view(*tokens.shape, -1)
            return out if errors is None else out + errors[layer]

        logits = forward(self.model, tokens, mlp_out=replace).logits
        per_layer = torch.stack([counts[layer] for layer in range(self.n_layers)], dim=-1).float()
        if not error:
            self.layer_sum += per_layer[:, self.first:].sum((0, 1)).double().cpu()
            self.layer_tokens += per_layer[:, self.first:].shape[0] * per_layer[:, self.first:].shape[1]
        return logits, per_layer.sum(-1)

    @torch.no_grad()
    def on_clean_inputs(self, tokens: torch.Tensor, first: int) -> dict:
        """Per layer, on the unmodified model's inputs and over the scored tokens: the reconstruction's squared
        error, the output's squared deviation from its mean, and the summed count (to be added up over batches)."""
        cap, recon, counts = self.clean_reconstruction(tokens)
        sse, spread = [], []
        for layer in range(self.n_layers):
            target = cap[layer, "mlp_out"].float()[:, first:]
            sse.append(float((recon[:, first:, layer] - target).pow(2).sum()))
            spread.append(float((target - target.mean((0, 1))).pow(2).sum()))
        return {"sse": sse, "spread": spread, "count": counts[:, first:].sum((0, 1)).double().tolist(),
                "tokens": tokens.shape[0] * (tokens.shape[1] - first)}


def load_cross_layer_transcoders(repo: str, n_layers: int, device: str, dtype=torch.bfloat16) -> list[dict]:
    """Every layer's encoder file and decoder file of a cross-layer transcoder in circuit-tracer's format."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    weights = []
    for layer in range(n_layers):
        enc = load_file(hf_hub_download(repo, f"W_enc_{layer}.safetensors"), device="cpu")
        dec = load_file(hf_hub_download(repo, f"W_dec_{layer}.safetensors"), device="cpu")
        known = {f"W_enc_{layer}", f"b_enc_{layer}", f"b_dec_{layer}", f"threshold_{layer}"}
        if not {f"W_enc_{layer}", f"b_enc_{layer}", f"b_dec_{layer}"} <= set(enc) <= known or set(dec) != {f"W_dec_{layer}"}:
            raise ValueError(f"{repo} layer {layer} holds {sorted(enc)} and {sorted(dec)}; a skip connection or another form is not read here")
        w_dec = dec[f"W_dec_{layer}"]
        if w_dec.shape[1] != n_layers - layer:
            raise ValueError(f"{repo} layer {layer}: decoders for {w_dec.shape[1]} layers, expected {n_layers - layer}")
        threshold = enc.get(f"threshold_{layer}")
        weights.append({"W_enc": enc[f"W_enc_{layer}"].to(device=device, dtype=dtype), "b_enc": enc[f"b_enc_{layer}"].to(device=device, dtype=dtype),
                        "b_dec": enc[f"b_dec_{layer}"].to(device=device, dtype=dtype), "W_dec": w_dec.to(device=device, dtype=dtype),
                        "threshold": None if threshold is None else threshold.to(device=device, dtype=dtype)})
    return weights


# ------------------------------------------------------------------------------------------- text: KL, loss, top-1, per token


@torch.no_grad()
def per_token(model, arm, rows: np.ndarray, batch_contexts: int, first: int, device: str) -> dict:
    """Per scored token: KL, top-1 agreement, count; per token with a next token: both losses."""
    kl, agree, count, ce_clean, ce_arm = [], [], [], [], []
    for start in range(0, rows.shape[0] - batch_contexts + 1, batch_contexts):
        batch = torch.from_numpy(np.array(rows[start:start + batch_contexts], dtype=np.int64)).to(device)
        clean = forward(model, batch).logits.log_softmax(-1)
        logits, counts = arm.run(batch)
        replaced = logits.float().log_softmax(-1)
        kl.append((clean.exp() * (clean - replaced)).sum(-1)[:, first:].flatten().cpu())
        agree.append((clean.argmax(-1) == replaced.argmax(-1))[:, first:].flatten().cpu())
        if counts is not None:
            count.append(counts[:, first:].flatten().cpu())
        target = batch[:, 1:].unsqueeze(-1)
        ce_clean.append(-clean[:, :-1].gather(-1, target).squeeze(-1)[:, first:].flatten().cpu())
        ce_arm.append(-replaced[:, :-1].gather(-1, target).squeeze(-1)[:, first:].flatten().cpu())
    return {"kl": torch.cat(kl).double(), "agree": torch.cat(agree), "count": torch.cat(count).double() if count else None,
            "ce_clean": torch.cat(ce_clean).double(), "ce_arm": torch.cat(ce_arm).double()}


def quantiles(x: torch.Tensor) -> dict:
    q = torch.quantile(x.float(), torch.tensor([p / 100 for p in PERCENTILES]))
    return {f"p{p}": float(v) for p, v in zip(PERCENTILES, q)}


def summarise(t: dict, seed: int = 0) -> dict:
    """Means, KL percentiles, and the same by decile of the count (tokens ranked by count, ties broken at random
    with ``seed``, cut into ten groups of equal size). A replacement with one count at every token has one group."""
    out = {"tokens": int(t["kl"].numel()), "kl": float(t["kl"].mean()), **{f"kl_{k}": v for k, v in quantiles(t["kl"]).items()},
           "top1_agreement": float(t["agree"].double().mean()), "ce_clean": float(t["ce_clean"].mean()),
           "ce_replaced": float(t["ce_arm"].mean()), "ce_delta": float(t["ce_arm"].mean() - t["ce_clean"].mean())}
    count = t["count"]
    if count is None:
        return out
    out.update({"active": float(count.mean()), "active_sd_over_tokens": float(count.std()),
                **{f"active_{k}": v for k, v in quantiles(count).items()}})
    if float(count.max() - count.min()) == 0:
        out["deciles"] = None
        return out
    noise = torch.from_numpy(np.random.default_rng(seed).random(count.numel()))
    order = torch.argsort(count + 1e-6 * noise, stable=True)
    deciles = []
    for group in torch.tensor_split(order, 10):
        k = t["kl"][group]
        deciles.append({"count_mean": float(count[group].mean()), "count_min": float(count[group].min()),
                        "count_max": float(count[group].max()), "kl": float(k.mean()),
                        **{f"kl_{name}": v for name, v in quantiles(k).items()},
                        "top1_agreement": float(t["agree"][group].double().mean())})
    out["deciles"] = deciles
    return out


# ------------------------------------------------------------------------------------------- benchmarks


BATCH_TOKENS = 8192      # padded tokens a batch of the benchmark passes; scripts/behaviour.py --batch-tokens lowers it on a card short of memory


def _batches(sequences: list[list[int]], max_tokens: int):
    """Indices of ``sequences`` in batches of similar length, at most ``max_tokens`` padded tokens each."""
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]))
    batch, longest = [], 0
    for i in order:
        n = len(sequences[i])
        if batch and max(longest, n) * (len(batch) + 1) > max_tokens:
            yield batch
            batch, longest = [], 0
        batch.append(i)
        longest = max(longest, n)
    if batch:
        yield batch


@torch.no_grad()
def continuation_logprobs(arm, items: list[tuple[list[int], list[int]]], device: str, max_tokens: int | None = None) -> list[float]:
    """Summed log-probability of each continuation after its context (right-padded batches: a causal model's
    padding after a sequence changes nothing before it)."""
    sequences = [c + x for c, x in items]
    out = [0.0] * len(items)
    for batch in _batches(sequences, max_tokens or BATCH_TOKENS):
        longest = max(len(sequences[i]) for i in batch)
        tokens = torch.zeros(len(batch), longest, dtype=torch.long)
        for row, i in enumerate(batch):
            tokens[row, :len(sequences[i])] = torch.tensor(sequences[i])
        logp = arm.run(tokens.to(device))[0].float().log_softmax(-1)
        for row, i in enumerate(batch):
            c, x = items[i]
            positions = torch.arange(len(c) - 1, len(c) + len(x) - 1, device=device)
            out[i] = float(logp[row, positions, torch.tensor(x, device=device)].sum())
    return out


@torch.no_grad()
def last_position_logprobs(arm, contexts: list[list[int]], ids: list[int], device: str, max_tokens: int | None = None) -> list[list[float]]:
    out = [None] * len(contexts)
    for batch in _batches(contexts, max_tokens or BATCH_TOKENS):
        longest = max(len(contexts[i]) for i in batch)
        tokens = torch.zeros(len(batch), longest, dtype=torch.long)
        for row, i in enumerate(batch):
            tokens[row, :len(contexts[i])] = torch.tensor(contexts[i])
        logp = arm.run(tokens.to(device))[0].float().log_softmax(-1)
        for row, i in enumerate(batch):
            out[i] = logp[row, len(contexts[i]) - 1, torch.tensor(ids, device=device)].tolist()
    return out


def answers(arm, data: Path, device: str, quick: bool, bos: int | None = None) -> dict:
    """Each benchmark's chosen answer per row, and its labels. ``bos``: a token put before every prompt."""
    lead = [] if bos is None else [bos]
    out = {}
    for name, norm in (("arc_easy", False), ("hellaswag", True)):
        rows = json.loads((data / f"{name}.json").read_text())[:40 if quick else None]
        items = [(lead + r["context"], c) for r in rows for c in r["choices"]]
        scores = continuation_logprobs(arm, items, device)
        chosen, at = [], 0
        for r in rows:
            s = scores[at:at + len(r["choices"])]
            at += len(r["choices"])
            if norm:
                s = [v / n for v, n in zip(s, r["chars"])]
            chosen.append(int(np.argmax(s)))
        out[name] = {"chosen": chosen, "labels": [r["label"] for r in rows]}
    mmlu = json.loads((data / "mmlu.json").read_text())
    rows = mmlu["rows"][:40 if quick else None]
    scores = last_position_logprobs(arm, [lead + r["context"] for r in rows], mmlu["letters"], device)
    out["mmlu"] = {"chosen": [int(np.argmax(s)) for s in scores], "labels": [r["label"] for r in rows]}
    return out


def benchmark_scores(chosen: dict, reference: dict | None) -> dict:
    out = {}
    for name, c in chosen.items():
        right = [a == b for a, b in zip(c["chosen"], c["labels"])]
        row = {"rows": len(right), "accuracy": float(np.mean(right))}
        if reference is not None:
            row["agreement_with_unmodified"] = float(np.mean([a == b for a, b in zip(c["chosen"], reference[name]["chosen"])]))
        out[name] = row
    return out


# ------------------------------------------------------------------------------------------- MIB behaviour


@torch.no_grad()
def logit_differences(model, arm, data: Path, device: str, quick: bool) -> dict:
    """Per task, the logit difference at the last token (MIB's metric) of the unmodified model and of the
    replacement, on the clean prompts (MIB's batches: a leading BOS, right padding)."""
    from lsae.experiments import circuits

    out = {}
    for task in ("ioi", "mcqa"):
        rows = [tuple(r) for r in json.loads((data / f"{task}.json").read_text())][:20 if quick else None]
        base, replaced = [], []
        for clean, _, last, answers_ in circuits.batches(model, rows, 10, device):
            base.append(circuits.logit_difference(forward(model, clean).logits.float(), last, answers_).cpu())
            replaced.append(circuits.logit_difference(arm.run(clean)[0].float(), last, answers_).cpu())
        b, r = torch.cat(base).double(), torch.cat(replaced).double()
        out[task] = {"examples": int(b.numel()), "logit_difference_unmodified": float(b.mean()),
                     "logit_difference_replaced": float(r.mean()), "share_kept": float(r.mean() / b.mean()),
                     "share_right_sign_unmodified": float((b > 0).double().mean()),
                     "share_right_sign_replaced": float((r > 0).double().mean())}
    return out


# ------------------------------------------------------------------------------------------- everything for one replacement


def with_bos(rows: np.ndarray, bos: int | None) -> np.ndarray:
    """``rows`` with ``bos`` put before every context (one more position), or as they are."""
    if bos is None:
        return rows
    return np.concatenate([np.full((rows.shape[0], 1), bos, dtype=np.int64), np.asarray(rows, dtype=np.int64)], axis=1)


def measure(model, arm, test_rows: np.ndarray, data: Path, device: str, first: int, batch_contexts: int,
            reference_answers: dict | None, quick: bool, bos: int | None = None) -> tuple[dict, dict]:
    """Every measure for one replacement; returns (result, its benchmark answers). With ``bos`` a token is put before
    every context and prompt, and the same original tokens are scored (one more leading position left out)."""
    second = np.load(data / "wikitext103-test-c256.npy")
    if quick:
        test_rows, second = test_rows[:batch_contexts * 2], second[:batch_contexts * 2]
    test_rows, second = with_bos(test_rows, bos), with_bos(second, bos)
    first = first + (bos is not None)
    if isinstance(arm, Transcoders):
        arm.reset()
    result = {"test_rows": summarise(per_token(model, arm, test_rows, batch_contexts, first, device))}
    if isinstance(arm, Transcoders):
        result["test_rows"]["active_per_layer"] = (arm.layer_sum / arm.layer_tokens).tolist()
    result["second_text"] = summarise(per_token(model, arm, second, batch_contexts, first, device))
    chosen = answers(arm, data, device, quick, bos)
    result["benchmarks"] = benchmark_scores(chosen, reference_answers)
    result["mib"] = logit_differences(model, arm, data, device, quick)
    return result, chosen


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)
