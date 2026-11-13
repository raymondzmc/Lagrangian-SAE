"""A sparse dictionary: SAE when it predicts its input, transcoder when it predicts another site.

    x' = x_in / in_scale                       (scalar scale, fitted once before training)
    z  = W_enc (x' - b_dec) + b_enc            (the bias subtraction only when pre_bias)
    a  = activation(z)                         (jumprelu | topk | batchtopk | hard_concrete | relu)
    y' = a W_dec + b_dec                       (decoder rows kept at unit norm)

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
        if cfg.activation.kind in ("jumprelu", "hard_concrete"):
            self.threshold = nn.Parameter(torch.full((self.n,), float(cfg.activation.initial_threshold)))
        if cfg.activation.kind == "batchtopk" or self._warm_start() is not None:
            self.register_buffer("inference_threshold", torch.tensor(-1.0))

        if cfg.activation.kind == "global_threshold":
            self.register_buffer("global_threshold", torch.tensor(float(cfg.activation.initial_threshold)))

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
        return x @ self.W_enc.T + self.b_enc

    def _warm_start(self):
        return getattr(self.cfg.activation, "warm_start", None)

    def _warming(self) -> bool:
        """Whether a jumprelu dictionary is still in the steps that select like BatchTopK."""
        warm = self._warm_start()
        return warm is not None and int(self.steps) < warm.steps

    def _activate(self, z: torch.Tensor, training: bool) -> tuple[torch.Tensor, Count]:
        act = self.cfg.activation
        if act.kind == "jumprelu" and not self._warming():
            acts = jumprelu(z, self.threshold, act.bandwidth, act.pre_gradient)
            ste = step(z, self.threshold, act.bandwidth, act.pre_gradient).sum(-1)
            return acts, Count(ste=ste, hard=ste.detach())
        if act.kind == "hard_concrete":
            return self._hard_concrete(z, training)
        r = torch.relu(z)
        if act.kind == "global_threshold":
            acts = r * (r > self.global_threshold)
            hard = (acts.detach() != 0).to(z.dtype).sum(-1)
            if training:  # the dual step: the threshold is the price an activation must exceed to be kept
                with torch.no_grad():
                    violation = ((hard.mean() - act.k) / act.k).clamp(-1.0, 1.0)
                    self.global_threshold.mul_(torch.exp(act.step_size * violation))
            return acts, Count(ste=hard, hard=hard)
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
                flat = r.flatten()
                values, indices = flat.topk(k * r.shape[0], sorted=False)
                acts = torch.zeros_like(flat).scatter_(0, indices, values).view_as(r)
                self._update_inference_threshold(values, momentum, start)
            else:
                if self.inference_threshold < 0:
                    raise RuntimeError("batchtopk has no inference threshold yet: the run ended before "
                                       "threshold_start_step, and without one every positive pre-activation passes")
                acts = r * (r > self.inference_threshold)
        hard = (acts.detach() != 0).to(z.dtype).sum(-1)
        return acts, Count(ste=hard, hard=hard)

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
        acts, count = self._activate(z, training=True)
        y = batch.x_tgt / self.out_scale
        y_hat = acts @ self._rows() + self.b_dec
        sse = (y_hat - y).pow(2).sum(-1)  # per token, normalised units

        per_token = sse if self.cfg.recon.reduction == "sum" else sse / self.d_out
        if self.cfg.recon.space == "raw":
            per_token = per_token * self.out_scale**2
        task_loss = self.cfg.recon.scale * per_token.mean()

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
            }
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
        return StepOutput(task_loss=task_loss, aux_loss=aux_loss, counts=counts,
                          acts=acts.detach(), metrics=metrics)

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
        return (acts @ self._rows() + self.b_dec) * self.out_scale, acts

    # ------------------------------------------------------- around the optimiser

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        self.W_dec.data = F.normalize(self.W_dec.data, dim=1)
        if self.cfg.activation.kind in ("jumprelu", "hard_concrete"):
            self.threshold.clamp_(min=0.0)  # below zero the gate would pass negative pre-activations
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


def _scale(x: torch.Tensor, kind: str) -> float:
    if kind == "unit_mean_sq":
        return math.sqrt(x.pow(2).sum(-1).mean().item())
    if kind == "mean_norm_sqrt_d":
        return x.norm(dim=-1).mean().item() / math.sqrt(x.shape[-1])
    raise ValueError(f"unknown normalisation {kind!r}")
