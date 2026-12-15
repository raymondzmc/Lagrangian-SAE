"""Forward passes a measure can read and edit.

``sparse_pass`` is an arm's sparse model exactly as ``NeuronMask._run`` runs it at inference (every MLP masked, the
trained correction on every layer), with two additions: it can hand back each layer's activations as the mask saw them
and what it kept, and an ``edit`` can change a layer after the mask has chosen. An edit takes
``(layer, raw, out, keep)`` and returns ``(out, keep)``: ``raw`` is the layer's activations in this pass, ``out`` what
the mask passes on (a dropped neuron at its off value) and ``keep`` which neurons it kept. For a correction with the
rank-1 term, that term's sums are taken again from the keep the edit returns, so a firing switched off leaves it too.

``original_pass`` is the unmodified model with an edit ``(layer, acts) -> acts``.
"""

from dataclasses import dataclass, field

import torch

from lsae.data.fused import forward


@dataclass
class Pass:
    logits: torch.Tensor
    raw: list[torch.Tensor] = field(default_factory=list)     # per layer [contexts, positions, neurons], if recorded
    kept: list[torch.Tensor] = field(default_factory=list)    # per layer, bool, after the edit, if recorded


@torch.no_grad()
def sparse_pass(mask, tokens: torch.Tensor, edit=None, record: bool = False) -> Pass:
    mask._require_prepared()
    kind = mask.cfg.mask.kind
    if kind == "topk_pooled" or getattr(mask.cfg.mask, "score", None) == "random":
        raise NotImplementedError(f"a {kind} mask needs the pass's pooled scores or batch key: not an arm of this search")
    home = mask.baseline.device
    rank1 = mask.cfg.correction == "recon_skip_rank1"
    result = Pass(logits=None)

    def rule(layer: int, acts: torch.Tensor) -> torch.Tensor:
        raw = acts.to(home)
        out, _, keep = mask._mask_layer(layer, raw, None, training=False)
        if edit is not None:
            out, keep = edit(layer, raw, out, keep)
            if rank1:      # as ``_mask_layer`` takes them, from the keep that now holds
                p = mask.correction_rank1_in[layer]
                mask._rank1_sums[layer] = torch.stack([(keep & (raw > 0)).to(p.dtype) @ p[0],
                                                       (keep & (raw < 0)).to(p.dtype) @ p[1]], dim=-1)
        if record:
            result.raw.append(raw)
            result.kept.append(keep)
        return out.to(acts.device)

    correct = mask._correct if mask.cfg.correction is not None else None
    result.logits = forward(mask.masked_model, tokens, mlp_post=rule, mlp_out=correct).logits.to(home)
    return result


@torch.no_grad()
def original_pass(model, tokens: torch.Tensor, edit=None, capture: bool = False) -> Pass:
    result = Pass(logits=None)

    def rule(layer: int, acts: torch.Tensor) -> torch.Tensor:
        if capture:
            result.raw.append(acts)
        return acts if edit is None else edit(layer, acts)

    result.logits = forward(model, tokens, mlp_post=rule if (edit is not None or capture) else None).logits
    return result


# ------------------------------------------------------------------------------------------- stock edits


def switch_off(mask, firings: torch.Tensor):
    """An edit for ``sparse_pass``: the firings ``[n, 4]`` (context, position, layer, neuron) go to their off value and
    out of the keep. Firings the mask did not keep are left as they are (already off)."""
    by_layer = {}
    for layer in firings[:, 2].unique().tolist():
        rows = firings[firings[:, 2] == layer]
        by_layer[layer] = (rows[:, 0], rows[:, 1], rows[:, 3])

    def edit(layer: int, raw: torch.Tensor, out: torch.Tensor, keep: torch.Tensor):
        if layer not in by_layer:
            return out, keep
        c, p, n = (index.to(out.device) for index in by_layer[layer])
        out, keep = out.clone(), keep.clone()
        out[c, p, n] = mask.baseline[layer][n].to(out.dtype)
        keep[c, p, n] = False
        return out, keep

    return edit


def unit_off(mask, layer: int, neuron: int, where: torch.Tensor):
    """An edit for ``sparse_pass``: one neuron at its off value at the (context, position) pairs of ``where`` (bool)."""

    def edit(at: int, raw: torch.Tensor, out: torch.Tensor, keep: torch.Tensor):
        if at != layer:
            return out, keep
        out, keep = out.clone(), keep.clone()
        there = where.to(out.device)
        out[..., neuron] = torch.where(there, mask.baseline[layer, neuron].to(out.dtype), out[..., neuron])
        keep[..., neuron] &= ~there
        return out, keep

    return edit


def unit_off_in_original(baseline: torch.Tensor, layer: int, neuron: int, where: torch.Tensor):
    """An edit for ``original_pass``: one neuron at ``baseline[layer, neuron]`` where ``where`` holds."""

    def edit(at: int, acts: torch.Tensor) -> torch.Tensor:
        if at != layer:
            return acts
        acts = acts.clone()
        acts[..., neuron] = torch.where(where.to(acts.device), baseline[layer, neuron].to(acts.dtype), acts[..., neuron])
        return acts

    return edit


def set_units(values: dict[int, tuple[torch.Tensor, torch.Tensor]]):
    """An edit for ``sparse_pass``: in layer ``l``, the neurons ``values[l][0]`` ([m]) take ``values[l][1]``
    ([contexts, positions, m]) at every position, whatever the mask chose (a simulated activation patched in). The keep
    is left as the mask made it."""

    def edit(layer: int, raw: torch.Tensor, out: torch.Tensor, keep: torch.Tensor):
        if layer not in values:
            return out, keep
        neurons, value = values[layer]
        out = out.clone()
        out[..., neurons.to(out.device)] = value.to(out.device, out.dtype)
        return out, keep

    return edit


# ------------------------------------------------------------------------------------------- reading a pass


def kl_per_token(reference_logits: torch.Tensor, logits: torch.Tensor, chunk: int = 4) -> torch.Tensor:
    """KL(reference || other) at every position, [contexts, positions], in nats. In chunks of contexts: the logits are
    large (a vocabulary of 150,000)."""
    out = []
    for start in range(0, reference_logits.shape[0], chunk):
        ref = reference_logits[start:start + chunk].float().log_softmax(-1)
        other = logits[start:start + chunk].float().log_softmax(-1)
        out.append((ref.exp() * (ref - other)).sum(-1))
    return torch.cat(out)


def signs(raw: torch.Tensor, baseline: torch.Tensor) -> torch.Tensor:
    """Which side of its off value each activation is on: 0 above, 1 below (the second half of a unit's index)."""
    return (raw < baseline).long()
