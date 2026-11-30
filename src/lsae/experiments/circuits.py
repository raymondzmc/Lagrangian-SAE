"""Circuit faithfulness against size on MIB's tasks, with a circuit made of MLP hidden neurons.

The protocol is MIB's circuit localisation track (Mueller et al., arXiv 2504.13151; code read at
hannamw/MIB-circuit-track): its data and filters, its metric (the logit difference between the clean answer and the
counterfactual's answer at the last token), its ablation (everything outside the circuit takes its activation on the
counterfactual prompt, at every position), its ten circuit sizes and its two areas, CPR and CMD.

What differs, and why the numbers are not comparable with MIB's published ones: MIB's graph has no MLP hidden
neuron (its "neuron" is a dimension of a node's output in the residual stream), and its circuits also select
attention heads and edges. Here a circuit is one fixed set of MLP hidden neurons for a task; attention is never
ablated, and a size is a share of the model's MLP neurons.
"""

import math

import numpy as np
import torch

from lsae.data.fused import forward

PERCENTAGES = (.001, .002, .005, .01, .02, .05, .1, .2, .5, 1)      # MIB's evaluation.py
TASKS = {"ioi": ("mib-bench/ioi", None), "mcqa": ("mib-bench/copycolors_mcqa", "4_answer_choices")}
TRAIN_EXAMPLES = {"ioi": 1000, "mcqa": None}                         # MIB's replicate.sh: 1,000 of IOI's training rows, all of MCQA's


# ------------------------------------------------------------------------------------------- the data


def first_id(tokenizer, text: str) -> int:
    return tokenizer(text, add_special_tokens=False).input_ids[0]


def n_ids(tokenizer, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def examples(rows, task: str, tokenizer) -> list[tuple[str, str, int, int]]:
    """(clean prompt, counterfactual prompt, correct token, incorrect token) for the rows MIB's loader keeps.

    IOI: the counterfactual is ``s2_io_flip_counterfactual`` (the code's default; the paper names ABC), the answers
    are the indirect object and the subject; rows whose three names differ in token count are dropped. MCQA: the
    counterfactual is ``symbol_counterfactual``; the answers are the clean answer's label and the counterfactual's."""
    out = []
    for x in rows:
        if task == "ioi":
            names = [f" {x['metadata'][key]}" for key in ("indirect_object", "subject", "random_c")]
            if len({n_ids(tokenizer, name) for name in names}) != 1:
                continue
            out.append((x["prompt"], x["s2_io_flip_counterfactual"]["prompt"], first_id(tokenizer, names[0]), first_id(tokenizer, names[1])))
        elif task == "mcqa":
            other = x["symbol_counterfactual"]
            clean, wrong = x["choices"]["label"][x["answerKey"]], str(other["choices"]["label"][other["answerKey"]])
            if n_ids(tokenizer, clean) != n_ids(tokenizer, wrong):
                continue
            out.append((x["prompt"], other["prompt"], first_id(tokenizer, clean), first_id(tokenizer, wrong)))
        else:
            raise ValueError(f"unknown task {task}")
    return out


def load_examples(task: str, split: str, tokenizer, limit: int | None = None) -> list[tuple[str, str, int, int]]:
    from datasets import load_dataset

    url, config = TASKS[task]
    rows = load_dataset(url, config, split=split) if config else load_dataset(url, split=split)
    kept = examples(rows, task, tokenizer)
    return kept if limit is None else kept[:limit]


def batches(model, rows: list[tuple[str, str, int, int]], batch_size: int, device) -> list[tuple]:
    """Token batches as MIB makes them (a leading BOS, padding on the right): clean ids, counterfactual ids, the last
    real position of each prompt, and the two answer tokens. A pair whose two prompts differ in length cannot be
    patched position by position and is left out; ``skipped(rows, model)`` counts them."""
    usable, out = [r for r in rows if same_length(model, r)], []
    for start in range(0, len(usable), batch_size):
        part = usable[start:start + batch_size]
        clean = model.to_tokens([r[0] for r in part], prepend_bos=True, padding_side="right").to(device)
        other = model.to_tokens([r[1] for r in part], prepend_bos=True, padding_side="right").to(device)
        lengths = torch.tensor([model.to_tokens(r[0], prepend_bos=True).shape[1] for r in part], device=device)
        answers = torch.tensor([[r[2], r[3]] for r in part], device=device)
        out.append((clean, other, lengths - 1, answers))
    return out


def same_length(model, row) -> bool:
    return model.to_tokens(row[0], prepend_bos=True).shape[1] == model.to_tokens(row[1], prepend_bos=True).shape[1]


def skipped(rows, model) -> int:
    return sum(not same_length(model, r) for r in rows)


# ------------------------------------------------------------------------------------------- the metric and the patched pass


def logit_difference(logits: torch.Tensor, last: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    """logit of the correct answer less the incorrect one's at each prompt's last token, [contexts]."""
    final = logits[torch.arange(logits.shape[0], device=logits.device), last]
    picked = final.gather(-1, answers)
    return picked[:, 0] - picked[:, 1]


def activations(model, tokens: torch.Tensor, n_layers: int) -> list[torch.Tensor]:
    captured = forward(model, tokens, capture={(layer, "mlp_post") for layer in range(n_layers)}, logits=False).captured
    return [captured[layer, "mlp_post"] for layer in range(n_layers)]


def patched_logits(model, clean: torch.Tensor, other_acts: list[torch.Tensor], circuit: torch.Tensor) -> torch.Tensor:
    """The model on the clean prompt with every MLP neuron outside ``circuit`` ([layers, neurons], bool) set, at
    every position, to its activation on the counterfactual prompt (taken from the unmodified counterfactual pass)."""
    def replace(layer: int, acts: torch.Tensor) -> torch.Tensor:
        return torch.where(circuit[layer], acts, other_acts[layer].to(acts.dtype))
    return forward(model, clean, mlp_post=replace).logits


@torch.no_grad()
def faithfulness_curve(model, data: list[tuple], order: torch.Tensor, n_layers: int, n_neurons: int, device,
                       percentages=PERCENTAGES) -> dict:
    """MIB's curve for one ranking of the MLP neurons (``order``: flat indices layer * n_neurons + neuron, best
    first). f = (m(C) - m(empty)) / (m(full) - m(empty)), each m the mean over the examples; the circuit at a size
    is the first ``int(share * n)`` neurons of the ranking."""
    total = n_layers * n_neurons
    sizes = [int(p * total) for p in percentages]
    circuits = []
    for size in sizes:
        flat = torch.zeros(total, dtype=torch.bool, device=device)
        flat[order[:size].to(device)] = True
        circuits.append(flat.view(n_layers, n_neurons))
    empty = torch.zeros(n_layers, n_neurons, dtype=torch.bool, device=device)
    sums, n = torch.zeros(len(sizes) + 2, dtype=torch.float64), 0
    for clean, other, last, answers in data:
        other_acts = activations(model, other, n_layers)
        scores = [logit_difference(forward(model, clean).logits, last, answers),
                  logit_difference(patched_logits(model, clean, other_acts, empty), last, answers)]
        scores += [logit_difference(patched_logits(model, clean, other_acts, c), last, answers) for c in circuits]
        sums += torch.stack([s.double().sum() for s in scores]).cpu()
        n += clean.shape[0]
    means = (sums / n).tolist()
    full, nothing, kept = means[0], means[1], means[2:]
    f = [(m - nothing) / (full - nothing) for m in kept]
    return {"examples": n, "sizes": sizes, "percentages": list(percentages), "m_full": full, "m_empty": nothing, "m": kept,
            "faithfulness": f, **areas(f, percentages)}


def areas(faithfulness: list[float], percentages=PERCENTAGES) -> dict:
    """MIB's two areas by the trapezoid rule on the shares themselves: CPR under the curve, CMD between it and 1."""
    cpr = cmd = 0.0
    for (x1, f1), (x2, f2) in zip(zip(percentages, faithfulness), list(zip(percentages, faithfulness))[1:]):
        cpr += (x2 - x1) * (f1 + f2) / 2
        cmd += (x2 - x1) * (abs(1 - f1) + abs(1 - f2)) / 2
    return {"cpr": cpr, "cmd": cmd}


# ------------------------------------------------------------------------------------------- rankings of the neurons


def order_of(scores: torch.Tensor, tie: torch.Tensor | None = None) -> torch.Tensor:
    """Flat neuron indices by falling score ([layers, neurons]); equal scores are ordered by ``tie`` (falling)."""
    flat = scores.flatten().double()
    if tie is not None:
        t = tie.flatten().double()
        flat = flat + 1e-9 * (t - t.min()) / (t.max() - t.min()).clamp_min(1e-30) * flat.abs().max().clamp_min(1.0)
    return torch.argsort(flat, descending=True, stable=True)


@torch.no_grad()
def activation_gap(model, data: list[tuple], n_layers: int, device) -> torch.Tensor:
    """Mean over examples and real positions of |activation on the clean prompt - on the counterfactual|."""
    total, n = None, 0
    for clean, other, last, _ in data:
        a, b = activations(model, clean, n_layers), activations(model, other, n_layers)
        real = (torch.arange(clean.shape[1], device=device)[None] <= last[:, None])[..., None]
        gap = torch.stack([((x - y).abs().float() * real).sum((0, 1)) for x, y in zip(a, b)])
        total = gap if total is None else total + gap
        n += int(real.sum())
    return total / n


def attribution(model, data: list[tuple], n_layers: int, device, steps: int = 1) -> torch.Tensor:
    """Attribution patching on the MLP neurons: the first-order estimate of what keeping a neuron (against patching
    it) adds to the metric, (clean activation - counterfactual activation) * d metric / d activation, summed over
    positions and averaged over examples. ``steps`` = 1 takes the gradient on the clean pass; more steps average it
    along the straight path from the counterfactual activations to the clean ones (integrated gradients)."""
    total, n = None, 0
    for clean, other, last, answers in data:
        with torch.no_grad():
            a, b = activations(model, clean, n_layers), activations(model, other, n_layers)
        grads = [torch.zeros_like(x, dtype=torch.float32) for x in a]
        for step in range(1, steps + 1):
            alpha = step / steps
            held = [(y + alpha * (x - y)).detach().requires_grad_(True) for x, y in zip(a, b)]
            logits = forward(model, clean, mlp_post=lambda layer, acts: held[layer].to(acts.dtype)).logits
            logit_difference(logits, last, answers).sum().backward()
            for g, h in zip(grads, held):
                g += h.grad.float() / steps
        score = torch.stack([((x - y).float() * g).sum((0, 1)) for x, y, g in zip(a, b, grads)])
        total = score if total is None else total + score
        n += clean.shape[0]
    return total / n


@torch.no_grad()
def keep_frequency(mask, data: list[tuple], device, first: int = 1) -> torch.Tensor:
    """How often a trained mask keeps each neuron on the task's clean prompts: the share of (example, real position)
    pairs, the first position left out as in training, in the masked model itself. [layers, neurons]."""
    total, n = None, 0
    for clean, _, last, _ in data:
        kept = mask.kept(clean)                                                      # [contexts, positions, layers, neurons]
        positions = torch.arange(clean.shape[1], device=device)[None]
        real = ((positions <= last[:, None]) & (positions >= first))[..., None, None]
        count = (kept & real).sum((0, 1)).float()
        total = count if total is None else total + count
        n += int(real.sum())
    return total / n


def random_order(n: int, seed: int) -> torch.Tensor:
    return torch.as_tensor(np.random.default_rng(seed).permutation(n))


def summary_row(name: str, curve: dict) -> str:
    return f"{name}: CPR {curve['cpr']:.3f}, CMD {curve['cmd']:.3f}, f at 1% {curve['faithfulness'][3]:.3f}, at 10% {curve['faithfulness'][6]:.3f}"


def is_finite(curve: dict) -> bool:
    return all(math.isfinite(x) for x in curve["faithfulness"])
