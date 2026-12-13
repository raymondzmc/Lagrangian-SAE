"""A sparse dictionary: SAE when it predicts its input, transcoder when it predicts another site.

    x' = x_in / in_scale                       (scalar scale, fitted once before training)
    z  = W_enc (x' - b_dec) + b_enc            (the bias subtraction only when pre_bias)
    z  = W_enc (x' - b_in) + b_enc             (with input_bias instead: a bias of the input's own, from its mean)
    a  = activation(z)                         (jumprelu | topk | batchtopk | hard_concrete | relu | global_threshold | hybrid)
    y' = a W_dec + b_dec                       (decoder rows kept at unit norm)
    y' = y' + x' W_skip                        (only with skip: a skip transcoder's affine skip, from zero)

The decoder is used through ``F.normalize``, so its gradient never has a component
along a row, and rows are set back to unit norm after every optimiser step.

The reconstruction returned to callers is ``y' * out_scale``, in the model's units.
The sparsity penalty is not computed here: ``training_step`` reports the count of
active latents and the objective decides what to do with it.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from lsae.config import DictionarySection
from lsae.objectives.estimators import jumprelu, step
from lsae.objectives.objective import Count
from lsae.trainables.base import Batch, StepOutput

DEAD_TOKENS_DEFAULT = 10_000_000  # used for the dead fraction when no auxiliary loss is configured
DENSE_FREQUENCY = 0.1  # a latent firing on more than this share of tokens is dense


class Dictionary(nn.Module):
    def __init__(self, cfg: DictionarySection, d_in: int, d_out: int):
        super().__init__()
        if cfg.pre_bias and d_in != d_out:
            raise ValueError("pre_bias subtracts the decoder bias from the input; widths must match")
        if cfg.tied_init and d_in != d_out:
            raise ValueError("tied_init copies the decoder into the encoder; widths must match")
        self.cfg = cfg
        self.d_in, self.d_out, self.n = d_in, d_out, cfg.n_latents

        decoder = F.normalize(torch.randn(self.n, d_out), dim=1)
        encoder = decoder.clone() if cfg.tied_init else F.normalize(torch.randn(self.n, d_in), dim=1)
        self.W_dec = nn.Parameter(decoder)
        self.W_enc = nn.Parameter(encoder)
        self.b_enc = nn.Parameter(torch.zeros(self.n))
        self.b_dec = nn.Parameter(torch.zeros(d_out))
        if cfg.skip:  # the affine skip of a skip transcoder, from zero: the dictionary starts as it would without it
            self.W_skip = nn.Parameter(torch.zeros(d_in, d_out))
        if cfg.input_bias == "mean":  # subtracted from the normalised input before the encoder; set in fit_scales
            self.b_in = nn.Parameter(torch.zeros(d_in))
        if cfg.activation.kind in ("jumprelu", "hard_concrete"):
            self.threshold = nn.Parameter(torch.full((self.n,), float(cfg.activation.initial_threshold)))
        if cfg.activation.kind == "batchtopk" or self._warm_start() is not None:
            self.register_buffer("inference_threshold", torch.tensor(-1.0))

        if cfg.activation.kind == "global_threshold":
            self.register_buffer("global_threshold", torch.tensor(float(cfg.activation.initial_threshold)))
        if cfg.activation.kind == "hybrid":
            self.register_buffer("threshold0", torch.full((self.n,), float(cfg.activation.initial_threshold)))
            self.delta = nn.Parameter(torch.zeros(self.n), requires_grad=cfg.activation.free)
            self.register_buffer("log_scale", torch.tensor(0.0))
            self.last_gate_multiplier = 0.0
            self._count_gradient = None
        if getattr(cfg.activation, "normalised", None) is not None:
            self.register_buffer("elasticity", torch.tensor(-1.0))  # negative: not measured yet
        if cfg.activation.kind == "global_threshold":
            if cfg.activation.hand_over is not None:
                self.register_buffer("log_cut", torch.tensor(float("nan")))  # running mean of the log of the batch's cut
                self.register_buffer("cut_drift", torch.tensor(0.0))  # its last change, per step
        if getattr(cfg.activation, "average_from_step", None) is not None:
            self.register_buffer("log_gate_sum", torch.tensor(0.0, dtype=torch.float64))
            self.register_buffer("log_gate_count", torch.tensor(0, dtype=torch.long))
        self.use_last_value = False  # score the threshold's last value where a mean of it would ship; not saved
        self.diagnose = False  # set by the loop on a step it logs: report the batch's cut and the gate's elasticity
        # Multiplies the gate's threshold(s) at inference only; not saved. Evaluation sets it to compare
        # dictionaries at one realised L0 (``evaluation.metrics.solve_gate_scale``).
        self.gate_scale = 1.0
        self._splice = None  # (model, site, first position), for a loss that also runs the model; never saved or trained
        self._diagnostics: dict[str, float] = {}

        self.register_buffer("in_scale", torch.tensor(1.0))
        self.register_buffer("out_scale", torch.tensor(1.0))
        self.register_buffer("scales_fitted", torch.tensor(False))
        self.register_buffer("steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("tokens_since_fired", torch.zeros(self.n, dtype=torch.long))
        self.register_buffer("window_fires", torch.zeros(self.n, dtype=torch.long))
        self.register_buffer("window_tokens", torch.tensor(0, dtype=torch.long))

    # ------------------------------------------------------------ before training

    @torch.no_grad()
    def fit_scales(self, batches: list[Batch]) -> None:
        """Set the input and target scales from the given batches."""
        kind = self.cfg.normalise.kind
        if kind != "none":
            self.in_scale.fill_(_scale(torch.cat([b.x_in for b in batches]), kind))
            self.out_scale.fill_(_scale(torch.cat([b.x_tgt for b in batches]), kind))
        if self.cfg.input_bias == "mean":
            if not batches:
                raise ValueError("input_bias 'mean' needs batches: set normalise.batches above zero")
            self.b_in.copy_(torch.cat([b.x_in for b in batches]).mean(0) / self.in_scale)
        if self.cfg.bias_init == "mean":
            if not batches:
                raise ValueError("bias_init 'mean' needs batches: set normalise.batches above zero")
            self.b_dec.copy_(torch.cat([b.x_tgt for b in batches]).mean(0) / self.out_scale)
        self.scales_fitted.fill_(True)

    @torch.no_grad()
    def calibrate(self, batches: list[Batch]) -> None:
        """Set every threshold so that its latent fires on ``target_l0 / n`` of the tokens given.

        With N tokens each latent is left with m = round(target_l0 * N / n) pre-activations
        above its threshold, so the L0 on these tokens is n * m / N.
        """
        cal = self.cfg.calibration
        if cal is None:
            return
        self._require_scales()
        n_tokens = sum(b.x_in.shape[0] for b in batches)
        m = max(1, round(cal.target_l0 * n_tokens / self.n))
        top = None
        for b in batches:
            z = self._pre(b.x_in)
            candidates = z if top is None else torch.cat([top, z], dim=0)
            top = candidates.topk(min(m + 1, candidates.shape[0]), dim=0).values
        self.threshold.copy_(top[-1].clamp(min=cal.min_threshold))

    # ------------------------------------------------------------------- forward

    def _require_scales(self) -> None:
        if not bool(self.scales_fitted):
            raise RuntimeError("call fit_scales before training, calibrating or reconstructing")

    def _rows(self) -> torch.Tensor:
        return F.normalize(self.W_dec, dim=1)

    def _pre(self, x_in: torch.Tensor) -> torch.Tensor:
        x = x_in / self.in_scale
        if self.cfg.pre_bias:
            x = x - self.b_dec
        if self.cfg.input_bias == "mean":
            x = x - self.b_in
        return x @ self.W_enc.T + self.b_enc

    def _decode(self, acts: torch.Tensor, x_in: torch.Tensor) -> torch.Tensor:
        """The reconstruction in normalised units: the active latents' rows and the bias, and with ``skip`` the
        linear map of the normalised input."""
        y_hat = acts @ self._rows() + self.b_dec
        if self.cfg.skip:
            y_hat = y_hat + (x_in / self.in_scale) @ self.W_skip
        return y_hat

    def _warm_start(self):
        return getattr(self.cfg.activation, "warm_start", None)

    def _warming(self) -> bool:
        """Whether a jumprelu dictionary is still in the steps that select like BatchTopK."""
        warm = self._warm_start()
        return warm is not None and int(self.steps) < warm.steps

    def _activate(self, z: torch.Tensor, training: bool) -> tuple[torch.Tensor, Count]:
        act = self.cfg.activation
        if act.kind == "jumprelu" and not self._warming():
            if training:
                self._note(z, self.threshold)
            theta = self.threshold if training else self._scaled(self.threshold)
            acts = jumprelu(z, theta, act.bandwidth, act.pre_gradient)
            ste = step(z, theta, act.bandwidth, act.pre_gradient).sum(-1)
            if act.tanh_scale is not None:  # the penalty then acts on magnitudes, and reaches the encoder through them
                return acts, Count(ste=torch.tanh(act.tanh_scale * acts).sum(-1), hard=ste.detach())
            return acts, Count(ste=ste, hard=ste.detach())
        if act.kind == "hybrid":
            theta = self.threshold0 * math.exp(float(self.log_scale) if training else self._shipped_log()) * torch.exp(self.delta)
            if not training:
                theta = self._scaled(theta)
            else:
                self._note(z, theta.detach())
            acts = jumprelu(z, theta, act.bandwidth)
            ste = step(z, theta, act.bandwidth).sum(-1)
            if training:
                if act.free:  # how the count answers to each offset, kept for the projection of the offsets' gradient
                    self._count_gradient = torch.autograd.grad(ste.mean(), self.delta, retain_graph=True)[0]
                with torch.no_grad():
                    self.log_scale.add_(self._normalised_log_step(z, theta.detach(), ste.detach().mean()))
            return acts, Count(ste=ste, hard=ste.detach())
        if act.kind == "hard_concrete":
            return self._hard_concrete(z, training)
        r = torch.relu(z)
        if act.kind == "global_threshold":
            return self._global_threshold(r, training)
        if act.kind == "relu":
            surrogate = r if act.surrogate == "l1" else torch.tanh(act.tanh_scale * r)
            return r, Count(ste=surrogate.sum(-1), hard=(r.detach() > 0).to(z.dtype).sum(-1))
        if act.kind == "topk":
            values, indices = r.topk(act.k, dim=-1, sorted=False)
            acts = torch.zeros_like(r).scatter_(-1, indices, values)
        else:  # batchtopk, or a jumprelu dictionary in its warm start
            if act.kind == "batchtopk":
                k, momentum, start = act.k, act.threshold_momentum, act.threshold_start_step
            else:
                k, momentum, start = act.warm_start.k, act.warm_start.threshold_momentum, 0
            if training:  # one budget of k per token, shared across the batch
                acts, values = _batch_top(r, k)
                self._update_inference_threshold(values, momentum, start)
                if self.diagnose:
                    cut = _smallest_positive(values)
                    if cut is not None:
                        self._note(r, cut, cut)
            else:
                if self.inference_threshold < 0:
                    raise RuntimeError("batchtopk has no inference threshold yet: the run ended before "
                                       "threshold_start_step, and without one every positive pre-activation passes")
                acts = r * (r > self._scaled(self.inference_threshold))
        hard = (acts.detach() != 0).to(z.dtype).sum(-1)
        return acts, Count(ste=hard, hard=hard)

    def _scaled(self, threshold: torch.Tensor) -> torch.Tensor:
        return threshold if self.gate_scale == 1.0 else threshold * self.gate_scale

    def _hard_concrete(self, z: torch.Tensor, training: bool) -> tuple[torch.Tensor, Count]:
        act = self.cfg.activation
        low, high = act.stretch
        logit = (z - self.threshold) / act.temperature
        r = torch.relu(z)
        deterministic = (torch.sigmoid(logit) * (high - low) + low).clamp(0.0, 1.0)
        hard = ((r * deterministic).detach() != 0).to(z.dtype).sum(-1)  # what inference would count
        if not training:
            return r * deterministic, Count(ste=hard, hard=hard)
        u = torch.rand_like(z).clamp(1e-6, 1.0 - 1e-6)
        sample = torch.sigmoid((torch.log(u) - torch.log1p(-u) + logit) / act.beta)
        gate = (sample * (high - low) + low).clamp(0.0, 1.0)
        count_logit = logit if act.penalty_to_encoder else (z.detach() - self.threshold) / act.temperature
        expected_open = torch.sigmoid(count_logit - act.beta * math.log(-low / high)).sum(-1)
        return r * gate, Count(ste=expected_open, hard=hard)

    def _global_threshold(self, r: torch.Tensor, training: bool) -> tuple[torch.Tensor, Count]:
        act = self.cfg.activation
        if training and act.hand_over is not None and int(self.steps) < act.hand_over.steps:
            acts, values = _batch_top(r, act.k)  # BatchTopK's selection, while the threshold follows its cut
            self._follow_cut(r, values)
        else:
            if training and act.start_at_first_cut and int(self.steps) == 0:
                with torch.no_grad():
                    self.global_threshold.copy_(r.flatten().topk(act.k * r.shape[0], sorted=False).values.min())
            if training:
                self._note(r, self.global_threshold)
            acts = r * (r > (self.global_threshold if training else self._scaled(self.shipped_threshold())))
            if training:  # the dual step: the threshold is the price an activation must exceed to be kept
                self._dual_step(r, (acts.detach() != 0).to(r.dtype).sum(-1).mean())
        if training:
            self._average(math.log(float(self.global_threshold)))
        hard = (acts.detach() != 0).to(r.dtype).sum(-1)
        return acts, Count(ste=hard, hard=hard)

    @torch.no_grad()
    def _average(self, log_gate: float) -> None:
        """Fold the log of the threshold (or of the common scale) as this step leaves it into the mean that ships."""
        start = getattr(self.cfg.activation, "average_from_step", None)
        if start is not None and int(self.steps) >= start:
            self.log_gate_sum += log_gate
            self.log_gate_count += 1

    def _shipped_log(self) -> float:
        """The log of the threshold (global) or of the common scale (hybrid) used at inference."""
        last = math.log(float(self.global_threshold)) if self.cfg.activation.kind == "global_threshold" else float(self.log_scale)
        if self.use_last_value or not hasattr(self, "log_gate_count") or int(self.log_gate_count) == 0:
            return last
        return float(self.log_gate_sum) / int(self.log_gate_count)

    def shipped_threshold(self) -> torch.Tensor:
        """A global threshold as used at inference: the mean of its log over the last steps where one is kept."""
        if self.use_last_value or not hasattr(self, "log_gate_count") or int(self.log_gate_count) == 0:
            return self.global_threshold
        return torch.exp(self.log_gate_sum / self.log_gate_count).to(self.global_threshold.dtype)

    @torch.no_grad()
    def _dual_step(self, r: torch.Tensor, l0: torch.Tensor) -> None:
        act = self.cfg.activation
        if act.normalised is None:
            violation = ((l0 - act.k) / act.k).clamp(-1.0, 1.0)
            self.global_threshold.mul_(torch.exp(act.step_size * violation))
            return
        self.global_threshold.mul_(math.exp(self._normalised_log_step(r, self.global_threshold, l0)))

    @torch.no_grad()
    def _normalised_log_step(self, r: torch.Tensor, theta, l0: torch.Tensor) -> float:
        """Component A: how far the log of the threshold (or of the thresholds' common scale) moves on this batch."""
        step = self.cfg.activation.normalised
        self._measure_elasticity(r, theta)
        low, high = step.elasticity_clamp
        elasticity = float(self.elasticity.clamp(low, high)) if self.elasticity > 0 else 1.0
        error = max(-1.0, min(1.0, math.log(float(l0) / self.cfg.activation.k))) if l0 > 0 else -1.0
        return step.gain / elasticity * error

    @torch.no_grad()
    def _measure_elasticity(self, r: torch.Tensor, theta) -> None:
        """Fold this batch's elasticity at ``theta`` into the running mean; a batch with nothing active is left out."""
        step = self.cfg.activation.normalised
        if step is None:
            return
        value = elasticity(r, theta, step.probe)
        if value is None:
            return
        if self.elasticity < 0:
            self.elasticity.fill_(value)
        else:
            self.elasticity.mul_(step.elasticity_decay).add_((1 - step.elasticity_decay) * value)

    @torch.no_grad()
    def _follow_cut(self, r: torch.Tensor, kept: torch.Tensor) -> None:
        """During the hand-over: the threshold is the running geometric mean of the smallest value kept."""
        act = self.cfg.activation
        cut = _smallest_positive(kept)
        if cut is None:
            return
        self._note(r, cut, cut)
        self._measure_elasticity(r, cut)
        log_cut = math.log(cut)
        if bool(torch.isnan(self.log_cut)):
            self.log_cut.fill_(log_cut)
        else:
            before = float(self.log_cut)
            self.log_cut.mul_(act.hand_over.decay).add_((1 - act.hand_over.decay) * log_cut)
            self.cut_drift.fill_(float(self.log_cut) - before)
        self.global_threshold.fill_(math.exp(float(self.log_cut)))
        if self.diagnose:
            self._diagnostics["cut_drift"] = float(self.cut_drift)
            if act.normalised is not None and self.elasticity > 0:
                # the count's relative error a controller of this gain would run at while the cut drifts like this
                self._diagnostics["predicted_l0_error"] = float(self.elasticity) * abs(float(self.cut_drift)) / act.normalised.gain

    @torch.no_grad()
    def _note(self, r: torch.Tensor, theta, cut: float | None = None) -> None:
        """On a step the loop logs: the smallest value BatchTopK would keep on this batch, and the gate's elasticity.

        ``theta`` is what the gate compares with: one value, or a threshold per latent, whose elasticity is then
        that of the count to a common scale of the thresholds."""
        if not self.diagnose:
            return
        act = self.cfg.activation
        k = getattr(act, "k", None) or (act.warm_start.k if self._warm_start() is not None else None)
        if cut is None and k is not None:
            cut = float(torch.relu(r).flatten().topk(k * r.shape[0], sorted=False).values.min())
        if cut is not None:
            self._diagnostics["cut"] = cut
        value = elasticity(r, theta)
        if value is not None:
            self._diagnostics["elasticity"] = value

    @torch.no_grad()
    def _update_inference_threshold(self, kept: torch.Tensor, momentum: float, start_step: int) -> None:
        """Move the running threshold towards the smallest positive value among those kept this step.

        The minimum is taken on the CPU, from the few values the selection kept. Taken on a laptop's GPU
        from a boolean index into the whole batch it came back NaN, with finite weights, when another job
        shared the GPU (2026-11-12); the stored threshold was then NaN for good and inference passed nothing.
        """
        if int(self.steps) < start_step:
            return
        kept = kept.detach().flatten().float().cpu()
        kept = kept[kept > 0]
        if kept.numel() == 0:
            return
        smallest = kept.min()
        if not bool(torch.isfinite(smallest)):
            raise RuntimeError(f"the running threshold's next value is not finite ({float(smallest)}) at step {int(self.steps)}")
        if self.inference_threshold < 0:
            self.inference_threshold.copy_(smallest)
        else:
            self.inference_threshold.mul_(momentum).add_((1 - momentum) * smallest)

    def training_step(self, batch: Batch) -> StepOutput:
        self._require_scales()
        z = self._pre(batch.x_in)
        self._diagnostics = {}
        acts, count = self._activate(z, training=True)
        y = batch.x_tgt / self.out_scale
        y_hat = self._decode(acts, batch.x_in)
        sse = (y_hat - y).pow(2).sum(-1)  # per token, normalised units

        per_token = sse if self.cfg.recon.reduction == "sum" else sse / self.d_out
        if self.cfg.recon.space == "raw":
            per_token = per_token * self.out_scale**2
        task_loss = self.cfg.recon.scale * per_token.mean()
        divergence = None
        if self.cfg.divergence is not None:
            divergence = self._divergence(batch.tokens, y_hat)
            error_loss = task_loss
            task_loss = 0.5 * (error_loss + (error_loss / (divergence + 1e-8)).detach() * divergence)

        with torch.no_grad():
            fired = acts != 0
            n_tokens = z.shape[0]
            self.tokens_since_fired += n_tokens
            self.tokens_since_fired[fired.any(0)] = 0
            self.window_fires += fired.sum(0)
            self.window_tokens += n_tokens
            variance = (y - y.mean(0)).pow(2).sum(-1).mean()
            fvu = (sse.mean() / variance).reshape(1)
            metrics = {
                "mse": float(sse.mean() / self.d_out),
                "fvu": float(fvu),
                "l0": float(count.hard.mean()),
                **self._diagnostics,
            }
            if self.diagnose and hasattr(self, "elasticity"):
                metrics["elasticity_mean"] = float(self.elasticity)
            if divergence is not None:
                metrics.update({"kl": float(divergence), "error_loss": float(error_loss)})
        # the batch's unexplained variance, for an objective term whose controller follows it
        counts = {"l0": count, "fvu": Count(ste=fvu, hard=fvu)}
        aux_loss = torch.zeros((), device=z.device, dtype=z.dtype)
        if self.cfg.aux is not None:
            error = self._aux_error(z, y, y_hat)
            aux_loss = self.cfg.aux.coefficient * error
            # The dead share with the unweighted error as its surrogate, so that an objective term
            # can put the auxiliary loss under a multiplier (its coefficient here is then zero).
            dead_share = (self.tokens_since_fired >= self.cfg.aux.dead_tokens).to(z.dtype).mean()
            counts["dead"] = Count(ste=error.reshape(1), hard=dead_share.reshape(1))
            if self.diagnose:
                with torch.no_grad():  # the dead latents with a positive pre-activation somewhere in the batch
                    dead = self.tokens_since_fired >= self.cfg.aux.dead_tokens
                    metrics["aux_reached"] = float((z[:, dead] > 0).any(0).float().mean()) if bool(dead.any()) else 0.0
        preact = getattr(self.cfg.activation, "preact_coefficient", None)
        if preact is not None and not self._warming():
            aux_loss = aux_loss + preact * torch.relu(self.threshold - z).sum(-1).mean()
        return StepOutput(task_loss=task_loss, aux_loss=aux_loss, counts=counts,
                          acts=acts.detach(), metrics=metrics)

    def attach_model(self, model, site, first: int) -> None:
        """Give the dictionary the model its reconstruction is spliced into; held in a list, so not a submodule."""
        self._splice = ([model], site, first)

    def _divergence(self, tokens: torch.Tensor | None, y_hat: torch.Tensor) -> torch.Tensor:
        """KL(model || model with this reconstruction at the site), averaged over every replaced position.
        The gradient reaches the dictionary through the model's later layers; the model's weights are frozen."""
        if self._splice is None:
            raise RuntimeError("a loss against the model's output needs the model: attach_model was not called")
        if tokens is None:
            raise RuntimeError("a loss against the model's output needs the batch's tokens")
        (model,), site, first = self._splice
        replacement = (y_hat * self.out_scale).reshape(tokens.shape[0], tokens.shape[1] - first, -1)

        def splice(value, hook):
            return torch.cat([value[:, :first], replacement.to(value.dtype)], dim=1)

        with torch.no_grad():
            clean = model(tokens, return_type="logits")[:, first:].log_softmax(-1)
        spliced = model.run_with_hooks(tokens, return_type="logits", fwd_hooks=[(site.target, splice)])[:, first:].log_softmax(-1)
        return (clean.exp() * (clean - spliced)).sum(-1).mean()

    def _aux_error(self, z: torch.Tensor, y: torch.Tensor, y_hat: torch.Tensor) -> torch.Tensor:
        """Dead latents reconstruct the main reconstruction's residual; unweighted.

        Form taken from dictionary_learning (trainers/top_k.py, get_auxiliary_loss), which
        follows OpenAI's normalized_mse: squared error of the dead latents' top-k
        reconstruction of the residual, divided by the residual's variance in the batch.
        """
        aux = self.cfg.aux
        zero = torch.zeros((), device=z.device, dtype=z.dtype)
        dead = self.tokens_since_fired >= aux.dead_tokens
        n_dead = int(dead.sum())
        if n_dead == 0:
            return zero
        dead_z = torch.relu(z[:, dead])
        values, indices = dead_z.topk(min(aux.k, n_dead), dim=-1, sorted=False)
        aux_acts = torch.zeros_like(dead_z).scatter_(-1, indices, values)
        residual = (y - y_hat).detach()
        error = (residual - aux_acts @ self._rows()[dead]).pow(2).sum(-1).mean()
        variance = (residual - residual.mean(0)).pow(2).sum(-1).mean()
        return (error / variance).nan_to_num(0.0)

    @torch.no_grad()
    def reconstruct(self, x_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruction in the model's units and the activations, as used at inference."""
        self._require_scales()
        acts, _ = self._activate(self._pre(x_in), training=False)
        return self._decode(acts, x_in) * self.out_scale, acts

    def inference_gate(self) -> torch.Tensor:
        """What a pre-activation must exceed to be kept at inference: one value, or one per latent."""
        act = self.cfg.activation
        if act.kind == "global_threshold":
            return self._scaled(self.shipped_threshold())
        if act.kind == "batchtopk" or self._warming():
            return self._scaled(self.inference_threshold)
        if act.kind == "jumprelu":
            return self._scaled(self.threshold.detach())
        if act.kind == "hybrid":
            return self._scaled((self.threshold0 * math.exp(self._shipped_log()) * torch.exp(self.delta)).detach())
        raise ValueError(f"a {act.kind} dictionary has no threshold at inference")

    @torch.no_grad()
    def inference_count(self, x_in: torch.Tensor) -> float:
        """How many activations the inference gate keeps on these tokens, in all."""
        self._require_scales()
        _, count = self._activate(self._pre(x_in), training=False)
        return float(count.hard.sum())

    # ------------------------------------------------------- around the optimiser

    @torch.no_grad()
    def before_optimizer_step(self) -> None:
        """The hybrid gate's projection: add to the offsets' gradient the multiple of the count's gradient that
        keeps a step along it from adding activations. The multiple is the multiplier of the budget constraint."""
        act = self.cfg.activation
        if act.kind != "hybrid" or not act.free or self.delta.grad is None or self._count_gradient is None:
            return
        g, c = self.delta.grad, self._count_gradient
        norm = float(c @ c)
        self.last_gate_multiplier = max(0.0, -float(g @ c) / norm) if norm > 0 else 0.0
        if self.last_gate_multiplier > 0:
            g.add_(self.last_gate_multiplier * c)

    def log_state(self) -> dict[str, float]:
        act = self.cfg.activation
        averaged = hasattr(self, "log_gate_count") and int(self.log_gate_count) > 0
        if act.kind == "global_threshold":
            return {"shipped_threshold": float(self.shipped_threshold())} if averaged else {}
        if act.kind != "hybrid":
            return {}
        state = {"gate_scale": math.exp(float(self.log_scale))}
        if averaged:
            state["shipped_gate_scale"] = math.exp(self._shipped_log())
        if act.free:
            state.update({"gate_multiplier": self.last_gate_multiplier, "offset_sd": float(self.delta.std())})
        return state

    @torch.no_grad()
    def load_from(self, state: dict[str, torch.Tensor]) -> None:
        """Start from another dictionary's saved state. Same kind of gate: everything is taken. A hybrid gate from
        a jumprelu dictionary: its thresholds become theta0, the offsets start at zero and the scale at one."""
        own = self.state_dict()
        missing, unexpected = set(own) - set(state), set(state) - set(own)
        if self.cfg.activation.kind == "hybrid" and "threshold" in state:
            own_only = {"threshold0", "delta", "log_scale", "elasticity", "log_gate_sum", "log_gate_count"}
            if unexpected - {"threshold", "inference_threshold"} or missing - own_only:
                raise ValueError(f"cannot start from that checkpoint: it lacks {sorted(missing - own_only)} and has "
                                 f"{sorted(unexpected - {'threshold', 'inference_threshold'})} besides its thresholds")
            self.load_state_dict({key: value for key, value in state.items() if key in own}, strict=False)
            self.threshold0.copy_(state["threshold"])
            return
        if missing or unexpected:
            raise ValueError(f"cannot start from that checkpoint: it lacks {sorted(missing)} and has {sorted(unexpected)} "
                             "that this dictionary does not")
        self.load_state_dict(state)

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)
        if self.cfg.activation.kind in ("jumprelu", "hard_concrete"):
            self.threshold.clamp_(min=0.0)  # below zero the gate would pass negative pre-activations
        if self.cfg.activation.kind == "hybrid" and self.cfg.activation.free:
            mean = self.delta.mean()  # what the offsets share belongs to the common scale
            self.delta.sub_(mean)
            self.log_scale.add_(mean)
        if self.cfg.activation.kind == "hybrid":
            self._average(float(self.log_scale))
        self.steps += 1
        warm = self._warm_start()
        if warm is not None and int(self.steps) == warm.steps:
            if self.inference_threshold < 0:
                raise RuntimeError("the warm start ended without a running threshold to start the thresholds from")
            self.threshold.fill_(float(self.inference_threshold))

    # -------------------------------------------------------------------- stats

    @torch.no_grad()
    def pop_window_stats(self) -> dict[str, float]:
        """Dead and dense fractions; the dense window restarts at each call."""
        dead_tokens = self.cfg.aux.dead_tokens if self.cfg.aux is not None else DEAD_TOKENS_DEFAULT
        dead = (self.tokens_since_fired >= dead_tokens).float().mean().item()
        tokens = int(self.window_tokens)
        dense = 0.0
        if tokens > 0:
            dense = (self.window_fires.float() / tokens > DENSE_FREQUENCY).float().mean().item()
        self.window_fires.zero_()
        self.window_tokens.zero_()
        return {"dead_frac": dead, "dense_frac": dense}


def _batch_top(r: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """BatchTopK's selection: the k * tokens largest values of the batch, and those values."""
    flat = r.flatten()
    values, indices = flat.topk(k * r.shape[0], sorted=False)
    return torch.zeros_like(flat).scatter_(0, indices, values).view_as(r), values


def _smallest_positive(kept: torch.Tensor) -> float | None:
    """The smallest positive value among those a selection kept, taken on the CPU; None when there is none."""
    kept = kept.detach().flatten().float().cpu()
    kept = kept[kept > 0]
    return float(kept.min()) if kept.numel() else None


@torch.no_grad()
def elasticity(r: torch.Tensor, theta, probe: float = 1.05) -> float | None:
    """Minus the slope of log L0 against the log of a common scale of the gate's threshold(s), by a central
    difference of ``probe`` either way on this batch. None when nothing is active."""
    def count(scale: float) -> float:
        return float((r > theta * scale).to(r.dtype).sum())

    at = count(1.0)
    if at == 0:
        return None
    return (count(1 / probe) - count(probe)) / (2 * math.log(probe) * at)


def _scale(x: torch.Tensor, kind: str) -> float:
    if kind == "unit_mean_sq":
        return math.sqrt(x.pow(2).sum(-1).mean().item())
    if kind == "mean_norm_sqrt_d":
        return x.norm(dim=-1).mean().item() / math.sqrt(x.shape[-1])
    raise ValueError(f"unknown normalisation {kind!r}")
