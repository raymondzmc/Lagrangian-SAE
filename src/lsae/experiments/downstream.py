"""Gate 4's pilot of the plan of 2026-11-17: neuron masks scored on IOI with MIB's data and faithfulness metric.

What MIB does (read in its code on 17 Nov, ``reports/data/2026-11-baseline-sources.md``): the counterfactual for IOI
is ``s2_io_flip_counterfactual``; the metric m is the logit of " " + indirect object minus that of " " + subject at
the last token of the clean prompt, with a BOS token prepended; examples whose names tokenise to more than one token
are left out; faithfulness is a ratio of means, ``(mean m(C) - mean m(empty)) / (mean m(N) - mean m(empty))``.

What is ours, and not comparable to MIB's leaderboard: the circuit is a set of MLP neurons kept per token (MIB's
neuron is an output dimension of a node); "empty" has every MLP neuron at its counterfactual value and attention
untouched; size is the share of MLP neurons kept on the scored positions of the test prompts.

Arms (the lead author's rule of 17 Nov): B, thresholds trained on IOI's train split against the KL of the last
position to the full model, dropped neurons at their counterfactual value, carries the pass rule; A, the learned
task-agnostic masks of gate 1, is reported beside it; uniform top-k and the attribution reference under the same
replacement are references. MIB's train, validation and test splits stay apart: training on train, the common
scale solved on validation, every reported number on test, scored once.
"""

import math
import statistics
from dataclasses import dataclass

import numpy as np
import torch

from lsae.data.fused import forward

COUNTERFACTUAL = "s2_io_flip_counterfactual"


@dataclass
class Pairs:
    """Clean and counterfactual prompts of one token length, and the two answer tokens of each."""

    clean: torch.Tensor          # [examples, positions]
    counterfactual: torch.Tensor
    right: torch.Tensor          # [examples]
    wrong: torch.Tensor


def ioi_pairs(model, rows: list[dict], device: str) -> tuple[list[Pairs], dict]:
    """MIB's IOI examples as token pairs grouped by length; those MIB would leave out, or whose two prompts differ
    in length, are dropped and counted."""
    groups: dict[int, list] = {}
    dropped = {"multi_token_name": 0, "length_differs": 0}
    for row in rows:
        names = [row["metadata"]["indirect_object"], row["metadata"]["subject"], row["metadata"]["random_c"]]
        ids = [model.to_tokens(" " + name, prepend_bos=False)[0] for name in names]
        if any(len(i) != 1 for i in ids):
            dropped["multi_token_name"] += 1
            continue
        clean = model.to_tokens(row["prompt"], prepend_bos=True)[0]
        other = model.to_tokens(row[COUNTERFACTUAL]["prompt"], prepend_bos=True)[0]
        if len(clean) != len(other):
            dropped["length_differs"] += 1
            continue
        groups.setdefault(len(clean), []).append((clean, other, int(ids[0]), int(ids[1])))
    out = [Pairs(torch.stack([g[0] for g in group]).to(device), torch.stack([g[1] for g in group]).to(device),
                 torch.tensor([g[2] for g in group], device=device), torch.tensor([g[3] for g in group], device=device))
           for _, group in sorted(groups.items())]
    return out, {"kept": sum(len(p.right) for p in out), **dropped}


def chunks(pairs: list[Pairs], size: int):
    for p in pairs:
        for start in range(0, len(p.right), size):
            yield Pairs(p.clean[start:start + size], p.counterfactual[start:start + size], p.right[start:start + size],
                        p.wrong[start:start + size])


def logit_difference(logits: torch.Tensor, p: Pairs) -> torch.Tensor:
    last = logits[:, -1]
    return last.gather(-1, p.right[:, None])[:, 0] - last.gather(-1, p.wrong[:, None])[:, 0]


@torch.no_grad()
def score(model, mask, pairs: list[Pairs], batch: int = 64, first: int = 1) -> dict:
    """Faithfulness of ``mask`` (dropped neurons at their counterfactual value) and the share of neurons it keeps."""
    full, empty, circuit, kept, n_tokens, n = 0.0, 0.0, 0.0, 0.0, 0, 0
    layers = model.cfg.n_layers
    for p in chunks(pairs, batch):
        full += logit_difference(forward(model, p.clean).logits, p).sum().item()
        patched = {}
        for layer in range(layers):
            patched[layer] = forward(model, p.counterfactual, capture={(layer, "mlp_post")}, logits=False).captured[layer, "mlp_post"]
        empty += logit_difference(forward(model, p.clean, mlp_post=lambda layer, acts: patched[layer]).logits, p).sum().item()
        logits, counts = mask.masked_logits(p.clean, counterfactual=p.counterfactual)
        circuit += logit_difference(logits, p).sum().item()
        kept += counts[:, first:].sum().item()
        n_tokens += p.clean.shape[0] * (p.clean.shape[1] - first)
        n += len(p.right)
    full, empty, circuit = full / n, empty / n, circuit / n
    return {"examples": n, "m_full": full, "m_empty": empty, "m_circuit": circuit,
            "faithfulness": (circuit - empty) / (full - empty), "active": kept / n_tokens,
            "share": kept / n_tokens / (layers * model.cfg.d_mlp)}


@torch.no_grad()
def last_position_kl(model, mask, pairs: list[Pairs], batch: int = 64) -> float:
    """Mean KL of the masked model's next-token distribution at the last position from the full model's."""
    total, n = 0.0, 0
    for p in chunks(pairs, batch):
        clean = forward(model, p.clean).logits[:, -1].log_softmax(-1)
        masked = mask.masked_logits(p.clean, counterfactual=p.counterfactual)[0][:, -1].log_softmax(-1)
        total += (clean.exp() * (clean - masked)).sum(-1).sum().item()
        n += len(p.right)
    return total / n


@torch.no_grad()
def solve_share(model, mask, pairs: list[Pairs], target: float, batch: int = 64, tolerance: float = 0.002) -> float:
    """The common scale on a threshold mask at which it keeps ``target`` neurons per token on ``pairs``."""
    if mask.cfg.mask.kind != "threshold":
        return 1.0

    def active(scale: float) -> float:
        mask.gate_scale = scale
        kept, tokens = 0.0, 0
        for p in chunks(pairs, batch):
            counts = mask.masked_logits(p.clean, counterfactual=p.counterfactual)[1]
            kept += counts[:, 1:].sum().item()
            tokens += p.clean.shape[0] * (p.clean.shape[1] - 1)
        return kept / tokens

    low, high = 1.0, 1.0
    while active(low) <= target and low > 1e-6:
        low /= 2
    while active(high) > target and high < 1e6:
        high *= 2
    scale = high
    for _ in range(40):
        scale = math.sqrt(low * high)
        count = active(scale)
        if abs(count - target) <= tolerance * target:
            break
        low, high = (scale, high) if count > target else (low, scale)
    mask.gate_scale = 1.0
    return scale


def train_task_mask(model, mask, objective, pairs: list[Pairs], steps: int, batch: int, lr: float, seed: int) -> list[dict]:
    """Thresholds trained on task pairs against the KL of the last position, dropped neurons at their counterfactual
    value, under ``objective`` (a multiplier on the count of kept neurons). Adam, linear warm-up over 10% of steps,
    then a half cosine to a tenth, as T3. Returns a log line every 50 steps."""
    from lsae.training.loop import lr_factor

    generator = np.random.default_rng(seed)
    batches = list(chunks(pairs, batch))
    optimizer = torch.optim.Adam(mask.parameters(), lr=lr)
    log = []
    for step in range(steps):
        for group in optimizer.param_groups:
            group["lr"] = lr * lr_factor(step, steps, max(1, steps // 10), 0.1)
        p = batches[int(generator.integers(len(batches)))]
        out = mask.training_step(p.clean, counterfactual=p.counterfactual, positions=slice(-1, None))
        loss = out.task_loss + objective.loss(out.counts).to(out.task_loss.device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        mask.after_optimizer_step()
        objective.update(out.counts)
        if step % 50 == 0 or step == steps - 1:
            log.append({"step": step, "kl_last": out.metrics["kl"], "active": out.metrics["active"], **objective.log()})
    return log


def monotone(curve: list[tuple[float, float]], slack: float = 0.0) -> bool:
    """Whether faithfulness never falls as the share kept rises (``slack``: a fall this small is allowed)."""
    points = sorted(curve)
    return all(b[1] >= a[1] - slack for a, b in zip(points, points[1:]))


def pilot_answer(curve_b: list[tuple[float, float]], full_point: float, lead_trained: list[float],
                 lead_random: list[float]) -> dict:
    """The pilot's rule: yes if arm B's curve is monotone and its full-budget point is within 1% of the full model,
    and the re-initialised control's lead is under half the trained model's (else the mask is building its gain)."""
    shape = monotone(curve_b) and abs(full_point - 1.0) <= 0.01
    control = statistics.fmean(lead_random) < 0.5 * statistics.fmean(lead_trained)
    return {"curve_ok": shape, "control_ok": control, "answer": "yes" if shape and control else "no"}


# ---------------------------------------------------------------------- stage C's shared size axis (one-run plan, 24 Nov)
# Every method chooses among MLP neurons only, attention is left intact, and a dropped neuron takes its value on the
# counterfactual prompt. Size is reported two ways: neurons active per token (``score``'s "active"), and distinct
# neurons used anywhere on the task. For a fixed circuit the two are equal.


@torch.no_grad()
def distinct_neurons(model, mask, pairs: list[Pairs], batch: int = 64, first: int = 1) -> int:
    """The number of neurons ``mask`` keeps on at least one scored token of ``pairs``."""
    ever = None
    for p in chunks(pairs, batch):
        kept = mask.kept(p.clean, counterfactual=p.counterfactual)[:, first:].flatten(0, 1).any(0)
        ever = kept if ever is None else ever | kept
    return int(ever.sum())


@torch.no_grad()
def static_score(model, keep: torch.Tensor, pairs: list[Pairs], batch: int = 64) -> dict:
    """Faithfulness of a fixed circuit: the neurons of ``keep`` ([layers, neurons]) run on the clean prompt at every
    token, all others take their counterfactual value. Its size is the same on both axes."""
    full, empty, circuit, n = 0.0, 0.0, 0.0, 0
    layers = model.cfg.n_layers
    keep = keep.to(pairs[0].clean.device)
    for p in chunks(pairs, batch):
        patched = {layer: forward(model, p.counterfactual, capture={(layer, "mlp_post")}, logits=False).captured[layer, "mlp_post"]
                   for layer in range(layers)}
        full += logit_difference(forward(model, p.clean).logits, p).sum().item()
        empty += logit_difference(forward(model, p.clean, mlp_post=lambda layer, acts: patched[layer]).logits, p).sum().item()
        circuit += logit_difference(forward(model, p.clean, mlp_post=lambda layer, acts: torch.where(keep[layer], acts, patched[layer])).logits, p).sum().item()
        n += len(p.right)
    full, empty, circuit = full / n, empty / n, circuit / n
    size = int(keep.sum())
    return {"examples": n, "faithfulness": (circuit - empty) / (full - empty), "active": float(size), "distinct": size,
            "share": size / (layers * model.cfg.d_mlp)}


def task_attribution(model, pairs: list[Pairs], batch: int = 64, first: int = 1) -> torch.Tensor:
    """One score a neuron, [layers, neurons]: the mean over examples and scored positions of |a - a'| |dm/da|, with a
    and a' the neuron's activation on the clean and the counterfactual prompt and m the answer's logit difference at
    the last position. The derivative is the total one, through every later layer (attribution patching at neuron
    level; the pilot of 18 Nov used the prompt's loss and a cut gradient)."""
    layers = model.cfg.n_layers
    total, n = None, 0
    for p in chunks(pairs, batch):
        with torch.no_grad():
            other = {layer: forward(model, p.counterfactual, capture={(layer, "mlp_post")}, logits=False).captured[layer, "mlp_post"]
                     for layer in range(layers)}
        values, shifts = {}, {}

        def shift(layer: int, acts: torch.Tensor) -> torch.Tensor:
            values[layer] = acts.detach()
            shifts[layer] = torch.zeros_like(acts, requires_grad=True)
            return acts + shifts[layer]

        with torch.enable_grad():
            m = logit_difference(forward(model, p.clean, mlp_post=shift).logits, p).sum()
            grads = torch.autograd.grad(m, [shifts[layer] for layer in range(layers)])
        score = torch.stack([((values[layer] - other[layer]).abs() * grads[layer].abs())[:, first:].sum((0, 1)) for layer in range(layers)])
        total = score if total is None else total + score
        n += p.clean.shape[0] * (p.clean.shape[1] - first)
    return (total / n).detach()


def top_neurons(scores: torch.Tensor, size: int) -> torch.Tensor:
    """The ``size`` neurons with the highest score, as a [layers, neurons] mask."""
    chosen = scores.flatten().topk(size).indices
    return torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device).scatter_(0, chosen, True).view_as(scores)


@torch.no_grad()
def neurons_by_prompt_share(model, mask, pairs: list[Pairs], share: float = 0.5, batch: int = 64, first: int = 1) -> int:
    """The number of neurons ``mask`` keeps (on at least one scored token) on at least ``share`` of the prompts."""
    used, n = None, 0
    for p in chunks(pairs, batch):
        on_prompt = mask.kept(p.clean, counterfactual=p.counterfactual)[:, first:].any(1)   # [prompts, layers, neurons]
        total = on_prompt.double().sum(0)
        used = total if used is None else used + total
        n += on_prompt.shape[0]
    return int((used / n >= share).sum())


def prompt_keep(model, p: Pairs, size: int, per: str, first: int = 1) -> tuple[torch.Tensor, dict]:
    """What a per-prompt attribution baseline keeps on the prompts of ``p``, [prompts, positions, layers, neurons],
    and the counterfactual activations. The score of a (position, neuron) pair is |a - a'| |dm/da| on that prompt
    (m: the answer's logit difference, total derivative). ``per`` "neurons": the ``size`` neurons with the highest
    score summed over the prompt's scored positions, kept at every position. ``per`` "pairs": the ``size`` times
    (scored positions) pairs with the highest score, so ``size`` neurons a token on average."""
    layers = model.cfg.n_layers
    with torch.no_grad():
        patched = {layer: forward(model, p.counterfactual, capture={(layer, "mlp_post")}, logits=False).captured[layer, "mlp_post"]
                   for layer in range(layers)}
    values, shifts = {}, {}

    def shift(layer: int, acts: torch.Tensor) -> torch.Tensor:
        values[layer] = acts.detach()
        shifts[layer] = torch.zeros_like(acts, requires_grad=True)
        return acts + shifts[layer]

    with torch.enable_grad():
        m = logit_difference(forward(model, p.clean, mlp_post=shift).logits, p).sum()
        grads = torch.autograd.grad(m, [shifts[layer] for layer in range(layers)])
    with torch.no_grad():
        score = torch.stack([(values[layer] - patched[layer]).abs() * grads[layer].abs() for layer in range(layers)], dim=2)
        prompts, positions = score.shape[:2]
        keep = torch.zeros(score.shape, dtype=torch.bool, device=score.device)
        if per == "neurons":
            chosen = score[:, first:].sum(1).flatten(1).topk(size, dim=1).indices
            on = torch.zeros(prompts, score[0, 0].numel(), dtype=torch.bool, device=score.device).scatter_(1, chosen, True)
            keep[:] = on.view(prompts, 1, *score.shape[2:])
        elif per == "pairs":
            scored = score[:, first:].flatten(1)
            chosen = scored.topk(size * (positions - first), dim=1).indices
            on = torch.zeros(scored.shape, dtype=torch.bool, device=score.device).scatter_(1, chosen, True)
            keep[:, first:] = on.view(prompts, positions - first, *score.shape[2:])
        else:
            raise ValueError(f"unknown per {per!r}")
    return keep, patched


def prompt_attribution_score(model, pairs: list[Pairs], size: int, per: str, batch: int = 64, first: int = 1) -> dict:
    """Faithfulness of the per-prompt attribution baseline (``prompt_keep``): kept pairs run on the clean prompt, all
    others take their counterfactual value. With it the neurons kept per scored token, and the distinct neurons kept
    on any prompt, on at least half and on every prompt."""
    full, empty, circuit, kept, n_tokens, n, used = 0.0, 0.0, 0.0, 0.0, 0, 0, None
    for p in chunks(pairs, batch):
        keep, patched = prompt_keep(model, p, size, per, first)
        with torch.no_grad():
            full += logit_difference(forward(model, p.clean).logits, p).sum().item()
            empty += logit_difference(forward(model, p.clean, mlp_post=lambda layer, acts: patched[layer]).logits, p).sum().item()
            circuit += logit_difference(forward(model, p.clean, mlp_post=lambda layer, acts: torch.where(keep[:, :, layer], acts, patched[layer])).logits, p).sum().item()
            kept += keep[:, first:].sum().item()
            n_tokens += p.clean.shape[0] * (p.clean.shape[1] - first)
            on_prompt = keep[:, first:].any(1).double().sum(0)
            used = on_prompt if used is None else used + on_prompt
            n += len(p.right)
    full, empty, circuit = full / n, empty / n, circuit / n
    return {"examples": n, "faithfulness": (circuit - empty) / (full - empty), "active": kept / n_tokens,
            "distinct": int((used > 0).sum()), "distinct_half": int((used / n >= 0.5).sum()), "distinct_all": int((used == n).sum())}
