"""A cross-layer transcoder, after Cross-Layer TopK (arXiv 2611.09233, sections 3 and A).

For every layer l the encoder reads the MLP's input x^l and gives pre-activations
``z^l = W_enc^l x^l``. An activation turns all layers' pre-activations into sparse,
non-negative activations a^l. The output of layer l's MLP is reconstructed from the
latents of that layer and all earlier ones:

    y_hat^l = sum over l' <= l of  a^l' W_dec^(l' -> l)

With ``cross_layer`` off, only the l' = l term exists: per-layer transcoders, trained
jointly. Inputs and targets are divided by one scale per layer, and the loss is the
squared error summed over layers, averaged over tokens.

Activations:

- ``jumprelu``: one learned threshold per latent, with the estimators of the dictionary.
- ``layer_topk``: in each layer, the k latents with the best score.
- ``cross_layer_topk``: per token, the K latents with the best score over all layers.
- ``cross_layer_batchtopk``: the K * tokens best scores of the whole batch (the paper's section 4.2). At inference it
  is gated as ``inference_gate`` says: by the same selection over the batch given ("batch", the default), by the
  paper's per-latent thresholds ("per_latent"), by thresholds on the activation given as a tensor, or by one
  threshold on the score given as a number.
- ``cross_layer_threshold``: one threshold on the score, held to the budget by a normalised dual step after a start
  that selects like cross-layer BatchTopK; the same gate in training and at inference.

A latent's score is its rectified pre-activation times the norm of all its decoder
weights joined together. Top-k budgets can start high and fall linearly.

Dead latents are served by one of two published losses: for top-k, dead latents picked
by a pooled top-k decode the error the live ones leave (section A of the paper, after Gao
et al.); for JumpReLU, pre-activations below their threshold are pulled up in proportion
to the latent's decoder norm (Conerly et al., as used for that paper's JumpReLU baseline).
"""

import math

import torch
from torch import nn

from lsae.config import CLTSection
from lsae.objectives.estimators import jumprelu, step
from lsae.objectives.objective import Count
from lsae.trainables.base import Batch, StepOutput
from lsae.trainables.dictionary import _scale, elasticity


class CrossLayerTranscoder(nn.Module):
    def __init__(self, cfg: CLTSection, n_layers: int, d_in: int, d_out: int):
        super().__init__()
        self.cfg = cfg
        self.n_layers, self.d_in, self.d_out, self.n = n_layers, d_in, d_out, cfg.n_latents
        bound_enc, bound_dec = 1 / math.sqrt(d_in), 1 / math.sqrt(d_out * n_layers)
        self.W_enc = nn.Parameter(torch.empty(n_layers, self.n, d_in).uniform_(-bound_enc, bound_enc))
        self.W_dec = nn.ParameterList([
            nn.Parameter(torch.empty(self.n, self._targets(layer), d_out).uniform_(-bound_dec, bound_dec))
            for layer in range(n_layers)])
        if cfg.bias:
            self.b_enc = nn.Parameter(torch.zeros(n_layers, self.n))
            self.b_dec = nn.Parameter(torch.zeros(n_layers, d_out))
        if cfg.activation.kind == "jumprelu":
            self.threshold = nn.Parameter(torch.full((n_layers, self.n), float(cfg.activation.initial_threshold)))
        self.register_buffer("in_scale", torch.ones(n_layers))
        self.register_buffer("out_scale", torch.ones(n_layers))
        self.register_buffer("scales_fitted", torch.tensor(False))
        self.register_buffer("steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("tokens_since_fired", torch.zeros(n_layers, self.n, dtype=torch.long))
        if cfg.activation.kind == "cross_layer_batchtopk":
            self.register_buffer("threshold_sum", torch.zeros(n_layers, self.n))
            self.register_buffer("threshold_count", torch.zeros(n_layers, self.n))
        if cfg.activation.kind == "cross_layer_threshold":
            self.register_buffer("score_threshold", torch.tensor(float(cfg.activation.initial_threshold)))
            self.register_buffer("elasticity", torch.tensor(-1.0))  # negative: not measured yet
            self.register_buffer("log_cut", torch.tensor(float("nan")))
            self.register_buffer("cut_drift", torch.tensor(0.0))
        if getattr(cfg.activation, "average_from_step", None) is not None:
            self.register_buffer("log_gate_sum", torch.tensor(0.0, dtype=torch.float64))
            self.register_buffer("log_gate_count", torch.tensor(0, dtype=torch.long))
        self.use_last_value = False  # score the threshold's last value where a mean of it would ship; not saved
        self.inference_gate = "batch"  # how a cross_layer_batchtopk transcoder is gated at inference; not saved
        self.diagnose = False  # set by the loop on a step it logs
        self._diagnostics: dict[str, float] = {}

    def _targets(self, layer: int) -> int:
        """How many layers a latent of ``layer`` writes to."""
        return self.n_layers - layer if self.cfg.cross_layer else 1

    # ------------------------------------------------------------ before training

    @torch.no_grad()
    def fit_scales(self, batches: list[Batch]) -> None:
        kind = self.cfg.normalise.kind
        if kind != "none":
            x = torch.cat([b.x_in for b in batches])
            y = torch.cat([b.x_tgt for b in batches])
            for layer in range(self.n_layers):
                self.in_scale[layer] = _scale(x[:, layer], kind)
                self.out_scale[layer] = _scale(y[:, layer], kind)
        self.scales_fitted.fill_(True)

    def calibrate(self, batches: list[Batch]) -> None:
        """Nothing to calibrate: thresholds start at their configured value."""

    def _require_scales(self) -> None:
        if not bool(self.scales_fitted):
            raise RuntimeError("call fit_scales before training or reconstructing")

    # ------------------------------------------------------------------- forward

    def _pre(self, x_in: torch.Tensor) -> torch.Tensor:
        z = torch.einsum("nld,lmd->nlm", x_in / self.in_scale[None, :, None], self.W_enc)
        return z + self.b_enc if self.cfg.bias else z

    def decoder_norms(self) -> torch.Tensor:
        """Norm of each latent's decoder weights to all its target layers joined, [layers, latents]."""
        return torch.stack([w.flatten(1).norm(dim=1) for w in self.W_dec])

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        """Normalised reconstruction of every layer's target from activations [tokens, layers, latents]."""
        y_hat = acts.new_zeros(acts.shape[0], self.n_layers, self.d_out)
        for layer, weight in enumerate(self.W_dec):
            reach = weight.shape[1]
            y_hat[:, layer:layer + reach] += (acts[:, layer] @ weight.flatten(1)).view(-1, reach, self.d_out)
        return y_hat + self.b_dec if self.cfg.bias else y_hat

    def _budget(self, training: bool) -> int:
        act = self.cfg.activation
        if not training or act.warmup_from is None or act.warmup_steps <= 0:
            return act.k
        progress = min(1.0, int(self.steps) / act.warmup_steps)
        return round(act.warmup_from + progress * (act.k - act.warmup_from))

    def _activate(self, z: torch.Tensor, training: bool) -> tuple[torch.Tensor, list[Count]]:
        """Activations [tokens, layers, latents] and one count per layer."""
        act = self.cfg.activation
        if act.kind == "jumprelu":
            acts = jumprelu(z, self.threshold, act.bandwidth)
            ste = step(z, self.threshold, act.bandwidth).sum(-1)  # [tokens, layers]
            return acts, [Count(ste=ste[:, layer], hard=ste[:, layer].detach()) for layer in range(self.n_layers)]
        rectified = torch.relu(z)
        score = (rectified * self.decoder_norms()).detach()
        budget = self._budget(training)
        if act.kind in ("cross_layer_batchtopk", "cross_layer_threshold"):
            keep = self._batch_gate(rectified, score, training)
        elif act.kind == "layer_topk":
            chosen = score.topk(budget, dim=-1).indices
            keep = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, chosen, True)
        else:
            chosen = score.flatten(1).topk(budget, dim=-1).indices
            keep = torch.zeros_like(score.flatten(1), dtype=torch.bool).scatter_(-1, chosen, True).view_as(score)
        acts = rectified * keep
        hard = (acts.detach() != 0).sum(-1).to(z.dtype)
        return acts, [Count(ste=hard[:, layer], hard=hard[:, layer]) for layer in range(self.n_layers)]

    @torch.no_grad()
    def _batch_gate(self, rectified: torch.Tensor, score: torch.Tensor, training: bool) -> torch.Tensor:
        """Which activations the two batch-level gates keep, [tokens, layers, latents]."""
        act = self.cfg.activation
        n_tokens = score.shape[0]
        thresholded = act.kind == "cross_layer_threshold"
        if not training and thresholded:
            return score > self.shipped_threshold()
        if training and (not thresholded or int(self.steps) < act.hand_over.steps):
            keep, cut = _select(score, self._budget(True) * n_tokens)
            self._note(score, cut, cut)
            if thresholded:  # the hand-over: the threshold follows the running geometric mean of the cut
                self._measure_elasticity(score, cut)
                if bool(torch.isnan(self.log_cut)):
                    self.log_cut.fill_(math.log(cut))
                else:
                    before = float(self.log_cut)
                    self.log_cut.mul_(act.hand_over.decay).add_((1 - act.hand_over.decay) * math.log(cut))
                    self.cut_drift.fill_(float(self.log_cut) - before)
                self.score_threshold.fill_(math.exp(float(self.log_cut)))
                self._average()
            elif int(self.steps) >= act.threshold_from_step:
                survived = keep & (rectified > 0)
                smallest = torch.where(survived, rectified, torch.full_like(rectified, float("inf"))).amin(0)
                fired = torch.isfinite(smallest)
                self.threshold_sum += torch.where(fired, smallest, torch.zeros_like(smallest))
                self.threshold_count += fired
            return keep
        if thresholded:
            keep = score > self.score_threshold
            if training:  # the dual step, towards the budget as scheduled for this step
                self._note(score, self.score_threshold)
                self._measure_elasticity(score, self.score_threshold)
                step = act.normalised
                low, high = step.elasticity_clamp
                elastic = float(self.elasticity.clamp(low, high)) if self.elasticity > 0 else 1.0
                l0 = float(keep.sum()) / n_tokens
                error = max(-1.0, min(1.0, math.log(l0 / self._budget(True)))) if l0 > 0 else -1.0
                self.score_threshold.mul_(math.exp(step.gain / elastic * error))
                self._average()
            return keep
        gate = self.inference_gate
        if isinstance(gate, str) and gate == "batch":
            return _select(score, act.k * n_tokens)[0]
        if isinstance(gate, str) and gate == "per_latent":
            return rectified > self.latent_thresholds()
        if isinstance(gate, torch.Tensor):
            return rectified > gate.to(rectified.device)
        return score > float(gate)

    @torch.no_grad()
    def _measure_elasticity(self, score: torch.Tensor, theta) -> None:
        step = self.cfg.activation.normalised
        value = elasticity(score, theta, step.probe)
        if value is None:
            return
        if self.elasticity < 0:
            self.elasticity.fill_(value)
        else:
            self.elasticity.mul_(step.elasticity_decay).add_((1 - step.elasticity_decay) * value)

    @torch.no_grad()
    def _note(self, score: torch.Tensor, theta, cut: float | None = None) -> None:
        """On a logged step: the smallest score cross-layer BatchTopK would keep, and the elasticity at the gate."""
        if not self.diagnose:
            return
        if cut is None:
            cut = _select(score, self._budget(True) * score.shape[0])[1]
        self._diagnostics = {"cut": cut}
        value = elasticity(score, theta)
        if value is not None:
            self._diagnostics["elasticity"] = value
        if hasattr(self, "cut_drift"):
            self._diagnostics["cut_drift"] = float(self.cut_drift)

    @torch.no_grad()
    def _average(self) -> None:
        start = getattr(self.cfg.activation, "average_from_step", None)
        if start is not None and int(self.steps) >= start:
            self.log_gate_sum += math.log(float(self.score_threshold))
            self.log_gate_count += 1

    def shipped_threshold(self) -> torch.Tensor:
        """The score threshold used at inference: the mean of its log over the last steps where one is kept."""
        if self.use_last_value or not hasattr(self, "log_gate_count") or int(self.log_gate_count) == 0:
            return self.score_threshold
        return torch.exp(self.log_gate_sum / self.log_gate_count).to(self.score_threshold.dtype)

    def latent_thresholds(self) -> torch.Tensor:
        """The paper's per-latent thresholds: each latent's smallest surviving activation, averaged over the training
        batches in which it survived at all; infinite for a latent that never did."""
        return torch.where(self.threshold_count > 0, self.threshold_sum / self.threshold_count.clamp(min=1),
                           torch.full_like(self.threshold_sum, float("inf")))

    def log_state(self) -> dict[str, float]:
        if self.cfg.activation.kind != "cross_layer_threshold":
            return {}
        return {"score_threshold": float(self.score_threshold), "shipped_threshold": float(self.shipped_threshold()),
                "elasticity_mean": float(self.elasticity)}

    def training_step(self, batch: Batch) -> StepOutput:
        self._require_scales()
        z = self._pre(batch.x_in)
        self._diagnostics = {}
        acts, per_layer = self._activate(z, training=True)
        y = batch.x_tgt / self.out_scale[None, :, None]
        y_hat = self.decode(acts)
        sse = (y_hat - y).pow(2).sum(-1)  # [tokens, layers], normalised units
        task_loss = sse.sum(-1).mean()

        counts = {"l0": Count(ste=torch.stack([c.ste for c in per_layer]).sum(0),
                              hard=torch.stack([c.hard for c in per_layer]).sum(0))}
        for layer, count in enumerate(per_layer):
            counts[f"l0_l{layer}"] = count
        if self.cfg.tanh_scale is not None:
            joined = self.decoder_norms()
            separate = torch.stack([w.norm(dim=2).sum(1) for w in self.W_dec])
            for name, norms in (("tanh_joined", joined), ("tanh_separate", separate)):
                measure = torch.tanh(self.cfg.tanh_scale * acts * norms).sum((1, 2))
                counts[name] = Count(ste=measure, hard=measure.detach())

        with torch.no_grad():
            fired = acts != 0
            n_tokens = z.shape[0]
            self.tokens_since_fired += n_tokens
            self.tokens_since_fired[fired.any(0)] = 0
            variance = (y - y.mean(0)).pow(2).sum(-1).mean(0)  # per layer
            fvu = sse.mean(0) / variance
            metrics = {"fvu": float(fvu.mean()), "l0": float(counts["l0"].hard.mean()), **self._diagnostics}
            for layer in range(self.n_layers):
                metrics[f"fvu_l{layer}"] = float(fvu[layer])
                metrics[f"l0_l{layer}"] = float(per_layer[layer].hard.mean())
        aux_loss = self._aux_loss(z, y, y_hat)
        return StepOutput(task_loss=task_loss, aux_loss=aux_loss, counts=counts, acts=acts.detach(),
                          metrics=metrics, n_tokens=n_tokens)

    def _aux_loss(self, z: torch.Tensor, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        aux = self.cfg.aux
        zero = torch.zeros((), device=z.device, dtype=z.dtype)
        if aux is None:
            return zero
        if aux.kind == "preact":
            shortfall = torch.relu(self.threshold - z) * self.decoder_norms()
            return aux.coefficient * shortfall.sum((1, 2)).mean()
        dead = self.tokens_since_fired >= aux.dead_tokens
        n_dead = int(dead.sum())
        if n_dead == 0:
            return zero
        score = (torch.relu(z) * self.decoder_norms()).detach().masked_fill(~dead[None], float("-inf")).flatten(1)
        chosen = score.topk(min(aux.k, n_dead), dim=-1).indices
        picked = torch.zeros_like(score, dtype=torch.bool).scatter_(-1, chosen, True) & dead.flatten()[None]
        aux_acts = (z.flatten(1) * picked).view_as(z)  # pre-activations, as in the paper
        error = (y - y_hat).detach()
        return aux.coefficient * (error - self.decode(aux_acts)).pow(2).sum((1, 2)).mean()

    @torch.no_grad()
    def reconstruct(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruction in the model's units and the activations, as used at inference."""
        self._require_scales()
        acts, _ = self._activate(self._pre(x_in), training=False)
        return self.decode(acts) * self.out_scale[None, :, None], acts

    # ------------------------------------------------------- around the optimiser

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        if self.cfg.activation.kind == "jumprelu":
            self.threshold.clamp_(min=0.0)
        self.steps += 1

    @torch.no_grad()
    def pop_window_stats(self) -> dict[str, float]:
        dead = self.tokens_since_fired >= self.cfg.dead_tokens
        return {"dead_frac": dead.float().mean().item()}


def _select(score: torch.Tensor, budget: int) -> tuple[torch.Tensor, float]:
    """The ``budget`` best scores of the whole batch: which they are, and the smallest of them."""
    flat = score.flatten()
    values, indices = flat.topk(budget, sorted=False)
    keep = torch.zeros_like(flat, dtype=torch.bool).scatter_(0, indices, True).view_as(score)
    return keep, float(values.min())
