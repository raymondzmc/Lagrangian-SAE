"""The improvement loop's probe (plans/archive/2026-11-27-improvement-loop.md, "Logging").

A neuron-mask run with ``log.probe`` set measures itself on one fixed batch of held-out contexts, the same for every
run: every 10 steps for the first 500 and every 50 after ("light" points), and at about ``deep_points`` log-spaced
steps the per-layer reads that cost a pass a layer ("deep" points). A step here is the number of optimiser steps
taken, so step 0 is the mask as prepared. Everything goes to ``runs/<id>/metrics.parquet`` in long form (step,
metric, layer, value; layer -1 is the whole model) under the names of ``SCHEMA``, which ``scripts/digest.py``
writes out as ``runs/SCHEMA.md``. Nothing here changes the run: the probe only reads, and the gradients it takes
on the probe batch are cleared before the next step.
"""

import math
import time
from pathlib import Path

import numpy as np
import torch

from lsae.data.fused import forward
from lsae.evaluation.mask import mask_budget, solve_mask_scale

WHOLE = -1
SELECTION = ("threshold", "neuron_log_scale", "log_alpha", "layer_log_shift")  # the one trained number per neuron that decides what is kept
CORRECTION = {"recon": "correction_recon", "skip": "correction_weight", "offset": "correction_bias", "scale": "correction_scale"}
POSITIONS = ((1, 16), (16, 64), (64, 128), (128, 256))

# name: (plain definition, unit, typical range, which direction is better)
SCHEMA = {
    "train_kl_window_mean": ("KL from the original model on the training batches since the last light point, mean", "nats", "0.05 to 5", "lower"),
    "train_kl_window_max": ("the largest single-batch training KL since the last light point", "nats", "0.05 to 10", "lower"),
    "train_kl_window_standard_deviation": ("spread of the single-batch training KL since the last light point", "nats", "0.005 to 0.5", "neither"),
    "train_penalty": ("the count penalty added to the loss at this step (multiplier times the excess count)", "nats", "0 to 1", "neither"),
    "multiplier": ("the dual multiplier on the count", "nats per neuron", "0 to 1", "neither"),
    "learning_rate": ("the base learning rate at this step (the selection numbers' if two groups)", "per step", "1e-6 to 0.1", "neither"),
    "gradient_norm": ("norm of the whole gradient on the training batch", "nats per unit", "0.1 to 100", "neither"),
    "validation_kl": ("KL from the original model on the probe batch at the count the mask keeps by itself", "nats", "0.05 to 5", "lower"),
    "validation_kl_at_exactly_k": ("KL on the probe batch with one common scale on the selection numbers solved so the mean count is K (deep points)", "nats", "0.05 to 5", "lower"),
    "gate_scale_for_exactly_k": ("that common scale; 1 means the mask already keeps K", "ratio", "0.8 to 1.2", "nearer 1"),
    "active_count": ("neurons kept per token on the probe batch (layer -1: all layers summed)", "neurons per token", "K", "nearer K"),
    "active_count_spread_over_tokens": ("standard deviation over probe tokens of the total kept", "neurons per token", "0 to 0.3 K", "neither"),
    "kept_overlap_with_topk": ("Jaccard overlap of the kept (token, neuron) pairs with the K/layers largest magnitudes of the same activations", "fraction 0 to 1", "0.2 to 1", "neither"),
    "kept_share_inside_own_count_topk": ("share of kept pairs that are among the c largest magnitudes of their token and layer, c being the number kept there (1 means the mask ranks as top-k does and differs only in how many it keeps where)", "fraction 0 to 1", "0.5 to 1", "neither"),
    "kept_change_from_previous_log": ("pairs kept at this point or the previous light point but not both, over the sum of the two sets", "fraction 0 to 1", "0 to 0.3", "neither"),
    "kept_overlap_with_previous_log": ("Jaccard overlap of the kept pairs with the previous light point's", "fraction 0 to 1", "0.5 to 1", "neither"),
    "kept_overlap_with_reference_mask": ("Jaccard overlap of the kept pairs with those of the reference run's final mask in its own model", "fraction 0 to 1", "0.2 to 1", "neither"),
    "selection_mean": ("mean of the trained selection numbers (thresholds or scales)", "selection units", "0.5 to 10", "neither"),
    "selection_spread": ("standard deviation of the selection numbers", "selection units", "0.1 to 5", "neither"),
    "selection_quantile_05": ("5th percentile of the selection numbers", "selection units", "", "neither"),
    "selection_quantile_25": ("25th percentile of the selection numbers", "selection units", "", "neither"),
    "selection_quantile_50": ("median of the selection numbers", "selection units", "", "neither"),
    "selection_quantile_75": ("75th percentile of the selection numbers", "selection units", "", "neither"),
    "selection_quantile_95": ("95th percentile of the selection numbers", "selection units", "", "neither"),
    "selection_movement_from_start": ("mean absolute change of the selection numbers since step 0, over their mean absolute value at step 0 (log scales start at 0: their change is not divided)", "ratio", "0 to 2", "neither"),
    "selection_gradient_share_nonzero": ("share of selection numbers with a non-zero gradient on the training batch", "fraction 0 to 1", "0.1 to 1", "neither"),
    "selection_gradient_norm": ("norm of the gradient on the selection numbers, training batch, whole loss", "nats per unit", "", "neither"),
    "selection_update_to_weight_ratio": ("norm of this step's change of the selection numbers over their norm", "ratio", "1e-5 to 1e-2", "neither"),
    "selection_gradient_half_batch_sign_agreement": ("share of selection numbers whose KL gradient has the same sign on the two halves of the probe batch, among those non-zero on both (0.5 is noise) (deep points)", "fraction 0 to 1", "0.5 to 0.8", "higher"),
    "correction_gradient_half_batch_cosine": ("cosine of the correction matrices' KL gradients on the two halves of the probe batch (deep points)", "cosine -1 to 1", "0 to 0.9", "higher"),
    "correction_recon_change_from_start": ("Frobenius norm of the re-mixing matrix minus the identity", "norm", "0 to 10", "neither"),
    "correction_skip_norm": ("Frobenius norm of the bypass matrix (from the MLP's input), which starts at zero", "norm", "0 to 10", "neither"),
    "correction_offset_norm": ("norm of the correction's offset vector", "norm", "0 to 1", "neither"),
    "correction_scale_change_from_start": ("absolute change of the per-layer scalar from 1 (the offset-and-scalar form only)", "ratio", "0 to 0.5", "neither"),
    "correction_recon_gradient_norm": ("norm of the gradient on the re-mixing matrix, training batch", "nats per unit", "", "neither"),
    "correction_skip_gradient_norm": ("norm of the gradient on the bypass matrix, training batch", "nats per unit", "", "neither"),
    "correction_update_to_weight_ratio": ("norm of this step's change of the correction's matrices over their norm (the identity counts in the norm)", "ratio", "1e-6 to 1e-2", "neither"),
    "correction_recon_top1_direction_share": ("share of the squared norm of (re-mixing matrix minus identity) in its largest direction (deep points)", "fraction 0 to 1", "0.05 to 0.9", "neither"),
    "correction_recon_top8_direction_share": ("the same for its 8 largest directions", "fraction 0 to 1", "0.2 to 1", "neither"),
    "correction_skip_top1_direction_share": ("share of the bypass matrix's squared norm in its largest direction (deep points)", "fraction 0 to 1", "0.05 to 0.9", "neither"),
    "correction_skip_top8_direction_share": ("the same for its 8 largest directions", "fraction 0 to 1", "0.2 to 1", "neither"),
    "output_share_from_kept_neurons": ("of what the replaced layer writes: mean norm of the kept neurons' part, over the sum of the three parts' mean norms", "fraction 0 to 1", "0.1 to 1", "neither"),
    "output_share_from_bypass": ("the same for the part computed from the MLP's input by the bypass matrix", "fraction 0 to 1", "0 to 0.8", "neither"),
    "output_share_from_offset": ("the same for the constant part: dropped neurons at their off value, the MLP's bias and the correction's offset", "fraction 0 to 1", "0 to 0.5", "neither"),
    "single_layer_kl": ("KL on the probe batch with only this layer's MLP replaced and every other layer original (deep points)", "nats", "0.0001 to 0.5", "lower"),
    "single_layer_fvu": ("with only this layer replaced: squared error of what it writes against the original MLP's output, over that output's variance (deep points)", "fraction", "0.01 to 1", "lower"),
    "validation_kl_position_1_15": ("probe KL on positions 1 to 15 of the context (deep points)", "nats", "", "lower"),
    "validation_kl_position_16_63": ("probe KL on positions 16 to 63", "nats", "", "lower"),
    "validation_kl_position_64_127": ("probe KL on positions 64 to 127", "nats", "", "lower"),
    "validation_kl_position_128_255": ("probe KL on positions 128 to 255", "nats", "", "lower"),
    "validation_kl_frequent_tokens": ("probe KL at positions whose input token is among the most frequent ids that make up half of the training text (deep points)", "nats", "", "lower"),
    "validation_kl_rare_tokens": ("probe KL at the other positions", "nats", "", "lower"),
    "probe_seconds": ("seconds this probe has taken so far", "seconds", "under 10% of the run", "lower"),
}


def mask_trains_weights(mask) -> bool:
    return mask.cfg.train == "weights"


def light_steps(n_steps: int) -> list[int]:
    """Every 10 steps up to 500, every 50 after, and the last step."""
    steps = set(range(0, min(n_steps, 500) + 1, 10)) | set(range(500, n_steps + 1, 50)) | {n_steps}
    return sorted(s for s in steps if s <= n_steps)


def deep_steps(n_steps: int, points: int) -> list[int]:
    """Step 0, the last step and log-spaced steps between 10 and the last, each moved to the nearest light step."""
    light = light_steps(n_steps)
    if n_steps <= 0 or points <= 2:
        return sorted({0, max(n_steps, 0)})
    wanted = [10 * (n_steps / 10) ** (i / (points - 2)) for i in range(points - 1)]
    return sorted({0, n_steps} | {min(light, key=lambda s: abs(s - w)) for w in wanted})


def snapshot_fractions(n_steps: int, points: int = 5) -> list[float]:
    """Fractions of training for ``log.snapshot_at``: ``points`` log-spaced steps from 1% of training to its end."""
    return [round(100 ** (i / (points - 1) - 1), 6) for i in range(points)] if n_steps > 0 else []


def frequent_ids(train_rows: np.ndarray, vocabulary: int) -> torch.Tensor:
    """A boolean per token id: among the most frequent ids that together make up half of ``train_rows``."""
    counts = np.bincount(np.asarray(train_rows, dtype=np.int64).ravel(), minlength=vocabulary)
    order = np.argsort(-counts)
    covered = np.cumsum(counts[order]) / max(1, counts.sum())
    frequent = np.zeros(vocabulary, dtype=bool)
    frequent[order[:int(np.searchsorted(covered, 0.5)) + 1]] = True
    return torch.from_numpy(frequent)


def jaccard(both: float, either: float) -> float:
    return both / either if either > 0 else 1.0


class Probe:
    def __init__(self, cfg, model, mask, objective, tokens: np.ndarray, path: Path, n_steps: int,
                 train_rows: np.ndarray | None = None, reference_kept: list[torch.Tensor] | None = None):
        self.cfg, self.model, self.mask, self.objective = cfg, model, mask, objective
        self.path = Path(path) / "metrics.parquet"
        self.rows_np = np.asarray(tokens)
        self.tokens = torch.from_numpy(np.array(tokens, dtype=np.int64)).to(cfg.run.device)
        self.first, self.k = mask.first, mask_budget(cfg)
        self.n_steps = n_steps
        self.light, self.deep = set(light_steps(n_steps)), set(deep_steps(n_steps, cfg.log.probe.deep_points))
        self.rows: list[tuple[int, str, int, float]] = []
        self.seconds = 0.0
        self.window: list[float] = []
        self.previous_kept: list[torch.Tensor] | None = None
        self.reference_kept = reference_kept
        self.before: dict[str, torch.Tensor] | None = None
        self.lean = bool(getattr(cfg.log.probe, "lean", False))   # no copies of the correction (large models)
        self.start = {name: p.detach().clone() for name, p in mask.named_parameters() if not self.lean or name in SELECTION}
        self.frequent = None
        if train_rows is not None:
            self.frequent = frequent_ids(train_rows, model.cfg.d_vocab).to(cfg.run.device)[self.tokens][:, self.first:]
        self.constant = [mask.baseline[layer] @ model.blocks[layer].mlp.W_out.float() + model.blocks[layer].mlp.b_out.float()
                         for layer in range(mask.n_layers)]  # what a layer writes with every neuron at its off value

    # ------------------------------------------------------------------ what the loop calls

    def wants(self, steps_done: int) -> bool:
        return steps_done in self.light or steps_done in self.deep

    def add(self, step: int, metric: str, value, layer: int = WHOLE) -> None:
        if metric not in SCHEMA:
            raise KeyError(f"{metric} is not in the probe's schema")
        self.rows.append((int(step), metric, int(layer), float(value)))

    def observe(self, kl: float) -> None:
        """Every step's training KL, kept until the next light point."""
        self.window.append(float(kl))

    def selection(self) -> tuple[str, torch.Tensor] | None:
        for name in SELECTION:
            p = getattr(self.mask, name, None)
            if isinstance(p, torch.nn.Parameter) and p.requires_grad:
                return name, p
        return None

    @torch.no_grad()
    def before_update(self, step_index: int) -> None:
        """After the backward pass of a step whose end is a light point: the gradients, and the values to compare."""
        steps_done = step_index + 1
        if not self.wants(steps_done):
            return
        began = time.time()
        chosen = self.selection()
        if chosen is not None and chosen[1].grad is not None:
            grad = chosen[1].grad
            self.add(steps_done, "selection_gradient_share_nonzero", (grad != 0).float().mean())
            self.add(steps_done, "selection_gradient_norm", grad.norm())
        for part in ("recon", "skip"):
            p = getattr(self.mask, CORRECTION[part], None)
            if p is not None and p.grad is not None:
                norms = p.grad.flatten(1).norm(dim=1)
                self.add(steps_done, f"correction_{part}_gradient_norm", p.grad.norm())
                for layer, value in enumerate(norms.tolist()):
                    self.add(steps_done, f"correction_{part}_gradient_norm", value, layer)
        self.before = {name: p.detach().clone() for name, p in self.mask.named_parameters()
                       if p.requires_grad and (not self.lean or name in SELECTION)}
        self.seconds += time.time() - began

    def after_update(self, step_index: int, row: dict) -> None:
        """After the optimiser step and the multiplier's: ``row`` holds the step's loss terms as the loop has them."""
        steps_done = step_index + 1
        if not self.wants(steps_done):
            return
        began = time.time()
        with torch.no_grad():
            for key in ("train_penalty", "multiplier", "learning_rate", "gradient_norm"):
                if row.get(key) is not None:
                    self.add(steps_done, key, row[key])
            if self.before is not None:
                chosen = self.selection()
                if chosen is not None and chosen[0] in self.before:
                    moved = (chosen[1] - self.before[chosen[0]]).norm()
                    self.add(steps_done, "selection_update_to_weight_ratio", moved / chosen[1].norm().clamp_min(1e-30))
                moved = weight = None
                for part in ("recon", "skip"):
                    name = CORRECTION[part]
                    if name in self.before:
                        p = getattr(self.mask, name)
                        d, w = (p - self.before[name]).flatten(1).pow(2).sum(1), p.flatten(1).pow(2).sum(1)
                        moved, weight = (d, w) if moved is None else (moved + d, weight + w)
                if moved is not None:
                    self.add(steps_done, "correction_update_to_weight_ratio", (moved.sum() / weight.sum().clamp_min(1e-30)).sqrt())
                    for layer, value in enumerate((moved / weight.clamp_min(1e-30)).sqrt().tolist()):
                        self.add(steps_done, "correction_update_to_weight_ratio", value, layer)
                self.before = None
        self.seconds += time.time() - began
        self.measure(steps_done)

    def close(self) -> dict:
        self.write()
        return {"probe_seconds": self.seconds, "probe_rows": len(self.rows), "probe_contexts": int(self.tokens.shape[0])}

    def write(self) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        steps, metrics, layers, values = zip(*self.rows) if self.rows else ((), (), (), ())
        table = pa.table({"step": pa.array(steps, pa.int32()), "metric": pa.array(metrics, pa.string()),
                          "layer": pa.array(layers, pa.int16()), "value": pa.array(values, pa.float64())})
        scratch = self.path.with_suffix(".parquet.part")
        pq.write_table(table, scratch)
        scratch.replace(self.path)

    # ------------------------------------------------------------------ the measurements

    def measure(self, step: int) -> None:
        began = time.time()
        deep = step in self.deep
        if self.window:
            window = torch.tensor(self.window, dtype=torch.float64)
            self.add(step, "train_kl_window_mean", window.mean())
            self.add(step, "train_kl_window_max", window.max())
            self.add(step, "train_kl_window_standard_deviation", window.std() if len(self.window) > 1 else 0.0)
            self.window = []
        with torch.no_grad():
            clean = forward(self.model, self.tokens).logits.log_softmax(-1)
            kl = self._full_pass(step, clean)
            self._parameters(step, deep)
            if deep:
                self._buckets(step, kl)
                self._at_exactly_k(step, clean)
                if not mask_trains_weights(self.mask):   # one layer replaced in a model whose weights all moved measures nothing
                    self._single_layers(step, clean)
            del clean
        if deep and not self.lean:   # two more backward passes and two copies of the gradients
            self._half_batch_gradients(step)
        self.seconds += time.time() - began
        self.add(step, "probe_seconds", self.seconds)
        if deep:
            self.write()
            if torch.cuda.is_available():
                # a deep point's passes leave the allocator fragmented, and a training step at 8 contexts has under
                # 2 GB to spare on a 24 GB card (a run of round 1 ran out of memory at its first step after one)
                torch.cuda.empty_cache()

    def _kl(self, clean: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        return (clean.exp() * (clean - logits.log_softmax(-1))).sum(-1)[:, self.first:]

    def _full_pass(self, step: int, clean: torch.Tensor) -> torch.Tensor:
        """Every layer replaced: the KL, the counts, the kept sets against top-k, the last point and the reference,
        and what each layer's output is made of. Returns the KL per scored token."""
        mask, first = self.mask, self.first
        mask._batch_key = 0
        pooled = mask._pooled(self.tokens) if mask.cfg.mask.kind == "topk_pooled" else None
        uniform = max(1, round(self.k / mask.n_layers))
        counts, kept = [], []
        tally = {key: [] for key in ("topk_both", "topk_either", "inside", "kept")}

        home = mask.baseline.device      # a trained copy spread over several cards hands each layer over

        def mask_layer(layer: int, acts: torch.Tensor) -> torch.Tensor:
            there, acts = acts.device, acts.to(home)
            out, count, keep = mask._mask_layer(layer, acts, pooled, training=False)
            out = out.to(there)
            keep, count = keep[:, first:], count[:, first:]
            magnitude = (acts[:, first:] - mask.baseline[layer]).abs()
            top = torch.zeros_like(keep).scatter_(-1, magnitude.topk(uniform, dim=-1).indices, True)
            ordered = magnitude.sort(dim=-1, descending=True).values
            own = ordered.gather(-1, (count.long() - 1).clamp_min(0).unsqueeze(-1))  # the count-th largest magnitude there
            tally["topk_both"].append(float((keep & top).sum()))
            tally["topk_either"].append(float((keep | top).sum()))
            tally["inside"].append(float((keep & (magnitude >= own)).sum()))
            tally["kept"].append(float(keep.sum()))
            counts.append(count)
            kept.append(keep)
            return out

        parts = {key: [] for key in ("neurons", "bypass", "offset")}

        def correct(layer: int, mlp_in: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
            form = mask.cfg.correction
            there, written, mlp_in = written.device, written.to(home), mlp_in.to(home)
            neurons, offset = (written - self.constant[layer])[:, first:], self.constant[layer]
            bypass = None
            if form in mask.REMIXED:
                neurons, offset = neurons @ mask.correction_recon[layer], offset @ mask.correction_recon[layer]
            if form == "scale":
                neurons, offset = neurons * mask.correction_scale[layer], offset * mask.correction_scale[layer]
            elif form is not None and form != "recon":
                bypass = mlp_in[:, first:] @ mask.correction_weight[layer]
            if form is not None:
                offset = offset + mask.correction_bias[layer]
            parts["neurons"].append(float(neurons.norm(dim=-1).mean()))
            parts["bypass"].append(0.0 if bypass is None else float(bypass.norm(dim=-1).mean()))
            parts["offset"].append(float(offset.norm()))
            return (written if form is None else mask._correct(layer, mlp_in, written)).to(there)

        # the model the mask sits in: the frozen one, or the trained copy of a run that trains the weights
        kl = self._kl(clean, forward(mask.masked_model, self.tokens, mlp_post=mask_layer, mlp_out=correct).logits.to(clean.device))
        self.add(step, "validation_kl", kl.mean())
        total = torch.stack(counts).sum(0)
        self.add(step, "active_count", total.mean())
        self.add(step, "active_count_spread_over_tokens", total.std())
        self.add(step, "kept_overlap_with_topk", jaccard(sum(tally["topk_both"]), sum(tally["topk_either"])))
        self.add(step, "kept_share_inside_own_count_topk", sum(tally["inside"]) / max(1.0, sum(tally["kept"])))
        for layer in range(mask.n_layers):
            self.add(step, "active_count", counts[layer].mean(), layer)
            self.add(step, "kept_overlap_with_topk", jaccard(tally["topk_both"][layer], tally["topk_either"][layer]), layer)
            self.add(step, "kept_share_inside_own_count_topk", tally["inside"][layer] / max(1.0, tally["kept"][layer]), layer)
            whole = parts["neurons"][layer] + parts["bypass"][layer] + parts["offset"][layer]
            for key, name in (("neurons", "output_share_from_kept_neurons"), ("bypass", "output_share_from_bypass"),
                              ("offset", "output_share_from_offset")):
                self.add(step, name, parts[key][layer] / max(whole, 1e-30), layer)
        for key, name in (("neurons", "output_share_from_kept_neurons"), ("bypass", "output_share_from_bypass"),
                          ("offset", "output_share_from_offset")):
            self.add(step, name, sum(parts[key]) / max(sum(sum(v) for v in parts.values()), 1e-30))
        for other, name in ((self.previous_kept, "previous_log"), (self.reference_kept, "reference_mask")):
            if other is None:
                continue
            both = [float((a & b).sum()) for a, b in zip(kept, other)]
            either = [float((a | b).sum()) for a, b in zip(kept, other)]
            sizes = [float(a.sum() + b.sum()) for a, b in zip(kept, other)]
            self.add(step, f"kept_overlap_with_{name}", jaccard(sum(both), sum(either)))
            if name == "previous_log":
                self.add(step, "kept_change_from_previous_log", (sum(either) - sum(both)) / max(1.0, sum(sizes)))
            for layer in range(mask.n_layers):
                if name == "previous_log":
                    self.add(step, "kept_change_from_previous_log", (either[layer] - both[layer]) / max(1.0, sizes[layer]), layer)
                else:
                    self.add(step, f"kept_overlap_with_{name}", jaccard(both[layer], either[layer]), layer)
        self.previous_kept = kept
        return kl

    def _parameters(self, step: int, deep: bool) -> None:
        mask = self.mask
        chosen = self.selection()
        if chosen is not None:
            name, p = chosen
            values = p.detach().float()
            self.add(step, "selection_mean", values.mean())
            self.add(step, "selection_spread", values.std())
            flat = values.flatten()
            sample = flat if flat.numel() <= 1_000_000 else flat[torch.randperm(flat.numel(), device=flat.device, generator=None)[:1_000_000]]
            for q, value in zip(("05", "25", "50", "75", "95"), torch.quantile(sample, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=flat.device)).tolist()):
                self.add(step, f"selection_quantile_{q}", value)
            moved, size = (values - self.start[name]).abs(), self.start[name].abs()
            unit = lambda x: x.mean() if x.mean() > 0 else torch.ones(())   # scales start at 0 in log units: movement is absolute  # noqa: E731
            self.add(step, "selection_movement_from_start", moved.mean() / unit(size))
            for layer in range(mask.n_layers):
                self.add(step, "selection_movement_from_start", moved[layer].mean() / unit(size[layer]), layer)
        eye = None
        for part, metric in (("recon", "correction_recon_change_from_start"), ("skip", "correction_skip_norm"),
                             ("offset", "correction_offset_norm"), ("scale", "correction_scale_change_from_start")):
            p = getattr(mask, CORRECTION[part], None)
            if p is None or not p.requires_grad:
                continue
            values = p.detach()
            if self.lean and part in ("recon", "skip"):   # one layer at a time: no temporary the size of the stack
                eye = torch.eye(values.shape[-1], device=values.device, dtype=values.dtype) if part == "recon" else 0.0
                norms = torch.stack([(values[layer] - eye).norm() for layer in range(values.shape[0])])
                self.add(step, metric, norms.pow(2).sum().sqrt())
                for layer, value in enumerate(norms.tolist()):
                    self.add(step, metric, value, layer)
                if deep:
                    squared = torch.stack([torch.linalg.svdvals((values[layer] - eye).float()).pow(2) for layer in range(values.shape[0])])
                    whole = squared.sum(-1).clamp_min(1e-30)
                    for n in (1, 8):
                        shares = squared[:, :n].sum(-1) / whole
                        self.add(step, f"correction_{part}_top{n}_direction_share", squared[:, :n].sum() / whole.sum())
                        for layer, value in enumerate(shares.tolist()):
                            self.add(step, f"correction_{part}_top{n}_direction_share", value, layer)
                continue
            if part == "recon":
                eye = torch.eye(values.shape[-1], device=values.device, dtype=values.dtype)
                values = values - eye
            if part == "scale":
                values = (values - 1).unsqueeze(-1)
            norms = values.flatten(1).norm(dim=1)
            self.add(step, metric, norms.pow(2).sum().sqrt())
            for layer, value in enumerate(norms.tolist()):
                self.add(step, metric, value, layer)
            if deep and part in ("recon", "skip"):
                squared = torch.linalg.svdvals(values.float()).pow(2)
                whole = squared.sum(-1).clamp_min(1e-30)
                for n in (1, 8):
                    shares = squared[:, :n].sum(-1) / whole
                    self.add(step, f"correction_{part}_top{n}_direction_share", squared[:, :n].sum() / whole.sum())
                    for layer, value in enumerate(shares.tolist()):
                        self.add(step, f"correction_{part}_top{n}_direction_share", value, layer)

    def _buckets(self, step: int, kl: torch.Tensor) -> None:
        positions = torch.arange(self.first, self.tokens.shape[1], device=kl.device)
        for low, high in POSITIONS:
            inside = (positions >= low) & (positions < high)
            if inside.any():
                self.add(step, f"validation_kl_position_{low}_{high - 1}", kl[:, inside].mean())
        if self.frequent is not None and self.frequent.any() and not self.frequent.all():
            self.add(step, "validation_kl_frequent_tokens", kl[self.frequent].mean())
            self.add(step, "validation_kl_rare_tokens", kl[~self.frequent].mean())

    def _at_exactly_k(self, step: int, clean: torch.Tensor) -> None:
        mask = self.mask
        solved = solve_mask_scale(self.model, mask, self.rows_np, self.tokens.shape[0], self.first, self.k, tolerance=0.002, max_steps=24)
        mask.gate_scale = solved["gate_scale"]
        try:
            logits, _ = mask.masked_logits(self.tokens)
        finally:
            mask.gate_scale = 1.0
        self.add(step, "validation_kl_at_exactly_k", self._kl(clean, logits).mean())
        self.add(step, "gate_scale_for_exactly_k", solved["gate_scale"])

    def _single_layers(self, step: int, clean: torch.Tensor) -> None:
        mask, first = self.mask, self.first
        mask._batch_key = 0
        pooled = mask._pooled(self.tokens) if mask.cfg.mask.kind == "topk_pooled" else None
        for only in range(mask.n_layers):
            seen = {}

            def mask_layer(layer: int, acts: torch.Tensor) -> torch.Tensor:
                if layer != only:
                    return acts
                block = self.model.blocks[layer].mlp
                seen["original"] = (acts.float() @ block.W_out.float() + block.b_out.float())[:, first:]
                return mask._mask_layer(layer, acts, pooled, training=False)[0]

            def correct(layer: int, mlp_in: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
                if layer != only:
                    return written
                new = written if mask.cfg.correction is None else mask._correct(layer, mlp_in, written)
                original = seen["original"]
                spread = (original - original.mean((0, 1))).pow(2).sum()
                seen["fvu"] = float((new[:, first:] - original).pow(2).sum() / spread.clamp_min(1e-30))
                return new

            logits = forward(self.model, self.tokens, mlp_post=mask_layer, mlp_out=correct).logits
            self.add(step, "single_layer_kl", self._kl(clean, logits).mean(), only)
            self.add(step, "single_layer_fvu", seen["fvu"], only)

    def _half_batch_gradients(self, step: int) -> None:
        """The KL gradient on each half of the probe batch: do the two halves agree on which way to move?"""
        mask = self.mask
        trained = {name: p for name, p in mask.named_parameters() if p.requires_grad}
        half = self.tokens.shape[0] // 2
        if not trained or half == 0:
            return
        grads = []
        with torch.enable_grad():
            for tokens in (self.tokens[:half], self.tokens[half:2 * half]):
                mask.zero_grad(set_to_none=True)
                mask.training_step(tokens).task_loss.backward()
                grads.append({name: p.grad.detach().clone() for name, p in trained.items() if p.grad is not None})
            mask.zero_grad(set_to_none=True)
        chosen = self.selection()
        if chosen is not None and all(chosen[0] in g for g in grads):
            a, b = grads[0][chosen[0]], grads[1][chosen[0]]
            both = (a != 0) & (b != 0)
            if both.any():
                self.add(step, "selection_gradient_half_batch_sign_agreement", ((a * b) > 0)[both].float().mean())
        names = [CORRECTION[part] for part in ("recon", "skip") if all(CORRECTION[part] in g for g in grads)]
        if names:
            a = torch.cat([grads[0][n].flatten() for n in names])
            b = torch.cat([grads[1][n].flatten() for n in names])
            self.add(step, "correction_gradient_half_batch_cosine", torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30))


@torch.no_grad()
def reference_kept(run_dir: str | Path, model, tokens: np.ndarray, device: str, first: int) -> list[torch.Tensor]:
    """The kept (token, neuron) pairs of another run's final mask on the probe batch, in that run's own model."""
    from lsae.build import build_trainable
    from lsae.config import RunConfig

    state = torch.load(Path(run_dir) / "checkpoint.pt", map_location=device, weights_only=True)
    cfg = RunConfig.model_validate(state["config"])
    mask = build_trainable(cfg, model).to(device)
    mask.load_state_dict(state["trainable"])
    kept = mask.kept(torch.from_numpy(np.array(tokens, dtype=np.int64)).to(device))
    return [kept[:, first:, layer].clone() for layer in range(mask.n_layers)]
