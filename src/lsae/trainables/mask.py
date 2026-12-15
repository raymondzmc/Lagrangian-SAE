"""A mask on the model's own MLP neurons (T3).

For neuron i of a layer with activation a_i after the nonlinearity (the value the MLP's
output projection multiplies), the masked model uses ``a_i`` when the neuron is kept and
its off value ``b_i`` otherwise. ``b_i`` is zero, or the neuron's mean activation: a GELU
neuron that is off sits a little below zero, and zeroing thousands of them removes a large
constant from the layer's output. A neuron's magnitude is ``|a_i - b_i|``. Three ways of
deciding what is kept:

- ``threshold``: kept when ``|a_i - b_i| / s_i > theta_i``, with one learned threshold per
  neuron (or, with ``per: layer``, one per layer and ``s`` the layer's mean of the neurons' scales). ``s_i`` is the neuron's mean magnitude, so thresholds and the kernel width are in
  each neuron's own units. Thresholds get gradients through the same straight-through
  estimators as JumpReLU and start at per-neuron percentiles, so that every neuron is kept
  on the same share of tokens.
- ``topk_layer``: the k largest magnitudes of each layer, per token. Nothing to train.
- ``topk_pooled``: the K largest of ``|a_i - b_i| / s_i`` over all layers, per token, ranked
  on the unmodified model's activations. Nothing to train.

- ``hard_concrete``: one gate per neuron, the same at every token (Louizos et al. 2018). In training each
  token draws ``z = clamp(sigmoid((log u - log(1 - u) + log_alpha) / T) * (high - low) + low, 0, 1)`` and the
  neuron's value is ``b + (a - b) z``; the count is the expected number of open gates. At inference the K gates
  with the largest ``log_alpha`` over all layers are kept at every token.

Per-layer top-k can also keep k neurons at random (``score: random``, a reference) or the k smallest magnitudes
(``inverse``). Pooled top-k can rank by ``|a_i - b_i| * |dCE/da_i|`` on the unmodified model (``attribution``, an
upper reference: CE is the context's summed next-token loss over the scored positions; the last position, which
has no loss after it, falls back to ``|a_i - b_i| / s_i``).

With ``correction: linear`` each layer also gets a linear map with bias from its MLP's input to its output, started
at zero and added to what the masked MLP writes (the recipe that brings a hand-set mask's KL down in the
neuron-basis literature). With ``train: correction`` only that map is trained and the mask stays as it is.

Either top-k can instead rank by ``|a_i - b_i| * ||w_i||``, with ``w_i`` the neuron's output
weights: the size of what dropping the neuron removes from the residual stream. That is a
quantity in the same units in every layer.

- ``band`` (published baselines, 13 Dec): the percentile-band mask of the Goodfire report. A neuron is kept when
  its signed activation lies outside a band between two of its own percentiles, symmetric in percentile rank around
  its median, taken on the unmodified model's calibration tokens. Nothing to train.

The model's weights are frozen and are not part of this module's state. The task loss is
the KL divergence from the unmodified model's next-token distribution to the masked
model's, averaged over tokens. Masks apply at every position; positions before
``first_position`` are neither counted nor scored.

With ``train: weights`` (published baselines, 13 Dec) the mask is applied to a copy of the model whose every weight
is trained (the student, part of this module's state); the model given stays frozen and is the teacher.
"""

import copy
import math

import torch
from torch import nn

from lsae.config import NeuronMaskSection
from lsae.data.fused import forward
from lsae.objectives.estimators import jumprelu, step
from lsae.objectives.objective import Count
from lsae.trainables.base import StepOutput


class _SliceGradient(torch.autograd.Function):
    """One layer's slice of a stacked parameter, as the forward pass uses it, with that slice's gradient added
    straight into the parameter's ``.grad``.

    Autograd's own route for ``parameter[layer]`` makes, at every layer of the backward pass, a zero tensor the size
    of the whole stack with the slice filled in, and sums those into a total it holds beside ``.grad`` until the
    pass ends. On Qwen3-14B the stack is 3.9 GiB: 80 such tensors a pass, and 11.7 GiB more at the peak than the
    gradients themselves, which is what kept a run from fitting an 80 GB card (8 Dec). The numbers are the same.
    ``value`` is the slice of the parameter's data; ``anchor`` only makes the result take part in the graph."""

    @staticmethod
    def forward(ctx, value, anchor, holder, layer):
        ctx.holder, ctx.layer = holder, layer
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad_output):
        parameter = ctx.holder[0]
        if grad_output is not None:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            parameter.grad[ctx.layer].add_(grad_output)
        return None, None, None, None


class NeuronMask(nn.Module):
    def __init__(self, cfg: NeuronMaskSection, model, first_position: int):
        super().__init__()
        self.cfg = cfg
        self._model = [model]  # in a list: not a submodule, so never trained or saved from here
        self.first = first_position
        self.n_layers, self.n_neurons = model.cfg.n_layers, model.cfg.d_mlp
        # a layerwise run (loss: fvu) trains and scores these layers, each by itself; every layer if none are named
        self.layerwise = cfg.loss == "fvu"
        self.layers = list(range(self.n_layers)) if cfg.layers is None else sorted(cfg.layers)
        if self.layers[-1] >= self.n_layers:
            raise ValueError(f"layers {cfg.layers} names a layer the model does not have ({self.n_layers} layers)")
        kind = cfg.mask.kind
        self.per_layer = kind == "threshold" and cfg.mask.per == "layer"
        if kind == "threshold":
            self.threshold = nn.Parameter(torch.zeros(self.n_layers, 1 if self.per_layer else self.n_neurons))
        if kind == "hard_concrete":
            self.log_alpha = nn.Parameter(torch.zeros(self.n_layers, self.n_neurons))
        if kind == "topk_scaled":
            self.neuron_log_scale = nn.Parameter(torch.zeros(self.n_layers, self.n_neurons))  # scale 1: plain top-k
            if not cfg.mask.learn_scale:
                self.neuron_log_scale.requires_grad_(False)
            if cfg.mask.learn_split:
                self.layer_log_shift = nn.Parameter(torch.zeros(self.n_layers))   # 0: the layer keeps its k
                self.register_buffer("split_mean", torch.tensor(cfg.mask.k, dtype=torch.float64))
        if kind == "topk_greedy":
            if cfg.mask.k % self.n_layers:
                raise ValueError(f"topk_greedy needs a budget that divides by {self.n_layers}: {cfg.mask.k}")
            self.register_buffer("greedy_k", torch.full((self.n_layers,), cfg.mask.k // self.n_layers, dtype=torch.long))
            self.greedy_history: list[dict] = []
            self._greedy_clean = None  # the unmodified model's output on the calibration batch in use
        if kind == "band":  # each neuron's band and its median, fitted in ``prepare`` and saved with the mask
            for name in ("band_low", "band_high", "band_centre"):
                self.register_buffer(name, torch.zeros(self.n_layers, self.n_neurons))
            self.band_check: dict | None = None  # what the fitted bands keep on their own calibration tokens
            if cfg.mask.track is not None:  # one factor a layer on its bands' widths, following the batch; saved
                self.register_buffer("band_track", torch.ones(self.n_layers, dtype=torch.float64))
        # One number a layer multiplying that layer's band widths, solved at evaluation so that every layer keeps
        # its own budget (``evaluation.mask.solve_layer_scales``); None in training. Not saved, like ``gate_scale``.
        self.layer_scale = None
        if cfg.train == "weights":
            # the student: a copy of the model whose weights this run trains under the mask (a submodule, so it is
            # trained and saved); ``self.model`` stays the frozen teacher
            # in single precision whatever the frozen model is held in: a rate of 1e-5 is under half precision's steps
            self.student = copy.deepcopy(model).float()
            if hasattr(self.student.cfg, "dtype"):
                self.student.cfg.dtype = torch.float32
            if cfg.student_devices > 1:
                if model.cfg.n_layers % cfg.student_devices:
                    raise ValueError(f"student_devices must divide the model's {model.cfg.n_layers} layers")
                self.student.cfg.n_devices = cfg.student_devices
                self._spread()
            for parameter in self.student.parameters():
                parameter.requires_grad_(True)
        if cfg.correction is not None:
            d = model.cfg.d_model
            if cfg.correction not in ("recon", "scale"):  # the bypass from the MLP's input; two forms have none
                self.correction_weight = nn.Parameter(torch.zeros(self.n_layers, d, d))
            if cfg.correction == "scale":  # an offset and one scalar a layer (plan of 25 Nov, item 3, step 2)
                self.correction_scale = nn.Parameter(torch.ones(self.n_layers))
            self.correction_bias = nn.Parameter(torch.zeros(self.n_layers, d))
            if cfg.correction in self.REMIXED:
                self.correction_recon = nn.Parameter(torch.eye(d).repeat(self.n_layers, 1, 1))
            if cfg.correction == "recon_skip_rank1":
                # our reading of the rank-1 form (config.py): per layer and sign, p of size d_mlp and q of size
                # d_model. q from zero: the form starts as recon_skip exactly. p from the usual start of a low-rank
                # term's first factor; with p at zero as well, neither would ever get a gradient.
                bound = 1.0 / math.sqrt(self.n_neurons)
                self.correction_rank1_in = nn.Parameter(torch.empty(self.n_layers, 2, self.n_neurons).uniform_(-bound, bound))
                self.correction_rank1_out = nn.Parameter(torch.zeros(self.n_layers, 2, d))
                self._rank1_sums: dict[int, torch.Tensor] = {}  # per layer, each token's sum of p over its kept neurons, by sign
        if cfg.train == "correction":
            for name in ("threshold", "log_alpha", "neuron_log_scale", "layer_log_shift"):
                if hasattr(self, name):
                    getattr(self, name).requires_grad_(False)
        averaging = kind == "threshold" and cfg.mask.average_from_step is not None
        if averaging:  # saved, so that a finished run can be scored at its average again
            self.register_buffer("threshold_sum", torch.zeros_like(self.threshold, dtype=torch.float64))
            self.register_buffer("threshold_count", torch.tensor(0, dtype=torch.long))
        else:          # not saved: a run before the plan of 2026-11-17 has no such entries
            self.threshold_count = torch.tensor(0, dtype=torch.long)
        self.use_averaged = False  # score with the averaged thresholds instead of the last ones
        if kind == "threshold" and cfg.mask.band_share is not None:
            # the reference width over each neuron's own: magnitudes and thresholds are multiplied by it before the
            # estimators see them, which is a kernel of that neuron's width (saved with the mask)
            self.register_buffer("kernel_ratio", torch.ones_like(self.threshold))
        if kind == "threshold" and cfg.instrument:
            for name in ("path_length", "reversals", "last_move", "before_step"):
                self.register_buffer(name, torch.zeros_like(self.threshold))
        if kind in ("topk_layer", "topk_scaled") and len(cfg.mask.k) != self.n_layers:
            raise ValueError(f"topk_layer needs one k per layer: {len(cfg.mask.k)} given for {self.n_layers} layers")
        out_norm = torch.stack([model.blocks[layer].mlp.W_out.detach().float().norm(dim=-1) for layer in range(self.n_layers)])
        self.register_buffer("out_norm", out_norm, persistent=False)  # the model's, so not part of this module's state
        self.register_buffer("scale", torch.ones(self.n_layers, self.n_neurons))
        self.register_buffer("baseline", torch.zeros(self.n_layers, self.n_neurons))
        self.register_buffer("prepared", torch.tensor(False))
        self.register_buffer("steps", torch.tensor(0, dtype=torch.long))
        # One number multiplying every threshold, solved at evaluation so that arms are scored at one count
        # (``evaluation.mask.solve_mask_scale``); 1 in training. Not saved: it belongs to a scoring, not the mask.
        self.gate_scale = 1.0

    REMIXED = ("recon_skip", "recon", "recon_skip_rank1")   # the forms with the re-mixing matrix

    def _spread(self) -> None:
        """Put the trained copy's blocks where the library's forward pass sends the residual stream (block ``i`` on
        card ``i // (layers / cards)``), the embedding with the first block and the final norm and unembedding with
        the last. On a machine without that many cards (a unit test, the laptop) everything stays where it is."""
        from transformer_lens.utilities import devices

        student = self.student
        if torch.device(student.cfg.device).type != "cuda" or torch.cuda.device_count() < student.cfg.n_devices:
            student.cfg.n_devices = 1
            return
        first = devices.get_device_for_block_index(0, student.cfg)
        last = devices.get_device_for_block_index(student.cfg.n_layers - 1, student.cfg)
        student.embed.to(first)
        student.hook_embed.to(first)
        for index, block in enumerate(student.blocks):
            block.to(devices.get_device_for_block_index(index, student.cfg))
        if hasattr(student, "ln_final"):
            student.ln_final.to(last)
        student.unembed.to(last)

    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        if self.cfg.train == "weights" and self.cfg.student_devices > 1:
            self.student.cfg.n_devices = self.cfg.student_devices
            self._spread()             # moving the module gathers the copy on one card: spread it again
        return out

    @property
    def model(self):
        return self._model[0]

    @property
    def masked_model(self):
        """The model the mask is applied to: the frozen model, or with ``train: weights`` this run's trained copy."""
        return self.student if self.cfg.train == "weights" else self.model

    # ------------------------------------------------------------ before training

    def _clean_activations(self, tokens: torch.Tensor) -> torch.Tensor:
        """Neuron activations of the unmodified model, [contexts, positions, layers, neurons]."""
        points = {(layer, "mlp_post") for layer in range(self.n_layers)}
        captured = forward(self.model, tokens, capture=points, logits=False).captured
        return torch.stack([captured[layer, "mlp_post"] for layer in range(self.n_layers)], dim=2)

    @torch.no_grad()
    def prepare(self, batches: list[torch.Tensor]) -> None:
        """Off values, per-neuron scales and, for a threshold mask, the starting thresholds.

        Off values and scales come from the unmodified model. Thresholds are set one layer at
        a time, each from that layer's activations with the earlier layers already masked,
        because a layer's activations change once the layers before it are masked. Every
        neuron then starts kept on the same number of calibration tokens, in the masked
        model itself.
        """
        if not batches:
            raise ValueError("a neuron mask needs calibration batches")
        greedy_batches = batches
        if self.cfg.calibration_contexts is None:
            batches = batches[:self.cfg.calibration_batches]  # a greedy mask is given more, for its moves
        n_tokens = sum(b.shape[0] * (b.shape[1] - self.first) for b in batches)
        if self.cfg.off_value == "mean":
            total = torch.zeros_like(self.baseline)
            for tokens in batches:
                total += self._clean_activations(tokens)[:, self.first:].sum((0, 1))
            self.baseline.copy_(total / n_tokens)
        total = torch.zeros_like(self.scale)
        for tokens in batches:
            total += (self._clean_activations(tokens)[:, self.first:] - self.baseline).abs().sum((0, 1))
        self.scale.copy_((total / n_tokens).clamp_min(1e-8))
        if self.cfg.mask.kind == "hard_concrete":
            share = self.cfg.mask.initial_active / (self.n_layers * self.n_neurons)
            start = self.cfg.mask.initial_log_alpha
            self.log_alpha.fill_(start if start is not None else float(torch.logit(torch.tensor(share))) + self._open_shift())
        if self.cfg.mask.kind == "topk_greedy":
            self.prepared.fill_(True)
            self._allocate(greedy_batches[:self.cfg.mask.greedy_batches])
            return
        if self.cfg.mask.kind == "band":
            self._fit_bands(batches)
            self.prepared.fill_(True)
            return
        if self.cfg.mask.kind != "threshold":
            self.prepared.fill_(True)
            return

        share = self.cfg.mask.initial_active / (self.n_layers * self.n_neurons)
        kept_tokens = max(1, round(share * n_tokens))  # tokens on which each neuron starts kept
        # ``units: layer_cut`` (improvement loop of 27 Nov): every neuron of a layer is measured in one unit, the
        # magnitude above which the layer keeps its share of (token, neuron) pairs, and every threshold starts at 1.
        # The mask then starts as a magnitude cut-off per layer (top-k's ranking, the count free to vary by token).
        cut_units = self.cfg.mask.units == "layer_cut"
        if self.per_layer or cut_units:  # (token, neuron) pairs kept in each layer
            kept_tokens = max(1, round(self.cfg.mask.initial_active / self.n_layers * n_tokens))
        for layer in range(self.n_layers):

            def earlier_masked(index: int, acts: torch.Tensor) -> torch.Tensor:
                # a layerwise run replaces one layer at a time, so every layer is calibrated on unmodified inputs
                if self.layerwise or index >= layer:
                    return acts
                return self._mask_layer(index, acts, None, training=False)[0]

            top = None
            for tokens in batches:
                acts = forward(self.model, tokens, capture={(layer, "mlp_post")}, mlp_post=earlier_masked,
                                     logits=False).captured[layer, "mlp_post"]
                magnitude = (acts[:, self.first:] - self.baseline[layer]).abs().flatten(0, 1)
                if not cut_units:
                    magnitude = magnitude / self._scale(layer)
                if self.per_layer or cut_units:
                    magnitude = magnitude.reshape(-1, 1)
                candidates = magnitude if top is None else torch.cat([top, magnitude], dim=0)
                top = candidates.topk(min(kept_tokens + 1, candidates.shape[0]), dim=0).values
            # halfway between the last magnitude kept and the first one dropped: exactly kept_tokens lie
            # above it, and none sits on it where rounding could tip it either way
            cut = (top[-1] + top[-2]) / 2 if top.shape[0] > 1 else top[-1]
            if cut_units:
                self.scale[layer] = cut.clamp_min(1e-8)
                self.threshold[layer] = 1.0
            else:
                self.threshold[layer] = cut
            if self.cfg.mask.band_share is not None and not self.per_layer:
                # each neuron's width: twice the distance from its threshold to the calibration token that makes
                # ``band_share`` of them lie nearer
                distances = []
                for tokens in batches:
                    acts = forward(self.model, tokens, capture={(layer, "mlp_post")}, mlp_post=earlier_masked,
                                         logits=False).captured[layer, "mlp_post"]
                    magnitude = (acts[:, self.first:] - self.baseline[layer]).abs().flatten(0, 1) / self._scale(layer)
                    distances.append((magnitude - self.threshold[layer]).abs())
                distances = torch.cat(distances, dim=0)
                rank = max(1, round(self.cfg.mask.band_share * distances.shape[0]))
                half_width = distances.kthvalue(rank, dim=0).values.clamp_min(1e-6)
                self.kernel_ratio[layer] = self.cfg.mask.bandwidth / (2 * half_width)
        self.prepared.fill_(True)

    @torch.no_grad()
    def _fit_bands(self, batches: list[torch.Tensor]) -> None:
        """Each neuron's band, from the unmodified model's signed activations on the calibration tokens. With ``n``
        tokens and a kept share ``f``, ``round(f n / 2)`` values lie beyond each edge; an edge is halfway between
        two neighbouring values, so none sits on it. The centre is the neuron's median. One layer at a time: a
        layer's activations on 500 contexts of Qwen3-0.6B are 1.6 GB."""
        share = self.cfg.mask.initial_active / (self.n_layers * self.n_neurons)
        n = sum(b.shape[0] * (b.shape[1] - self.first) for b in batches)
        tail = round(share * n / 2)
        check = {"tokens": n, "kept_share": share, "values_beyond_each_edge": tail, "share_min": [], "share_max": [], "count": []}
        for layer in range(self.n_layers):
            acts = torch.cat([forward(self.model, tokens, capture={(layer, "mlp_post")}, logits=False)
                              .captured[layer, "mlp_post"][:, self.first:].flatten(0, 1) for tokens in batches])
            kept = torch.zeros(self.n_neurons, device=acts.device)
            for start in range(0, self.n_neurons, 512):      # the sort's index tensor is twice the values' size
                columns = slice(start, start + 512)
                ordered = acts[:, columns].sort(dim=0).values
                self.band_centre[layer, columns] = (ordered[(n - 1) // 2] + ordered[n // 2]) / 2
                if tail <= 0:                     # nothing is kept
                    low, high = torch.full_like(ordered[0], -torch.inf), torch.full_like(ordered[0], torch.inf)
                elif 2 * tail >= n:               # everything is kept: the band is empty
                    low, high = torch.full_like(ordered[0], torch.inf), torch.full_like(ordered[0], -torch.inf)
                else:
                    low = (ordered[tail - 1] + ordered[tail]) / 2
                    high = (ordered[n - tail - 1] + ordered[n - tail]) / 2
                self.band_low[layer, columns], self.band_high[layer, columns] = low, high
                kept[columns] = ((acts[:, columns] < low) | (acts[:, columns] > high)).float().mean(0)
            check["share_min"].append(float(kept.min()))
            check["share_max"].append(float(kept.max()))
            check["count"].append(float(kept.sum()))
            del acts
        self.band_check = check

    def _band_edges(self, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """A layer's band edges as they are scored: every band widened or narrowed around its neuron's median by the
        common factor and the layer's own (both 1 in training)."""
        factor = self.gate_scale * (1.0 if self.layer_scale is None else float(self.layer_scale[layer]))
        if hasattr(self, "band_track"):
            factor = factor * float(self.band_track[layer])
        low, high = self.band_low[layer], self.band_high[layer]
        if factor == 1.0:
            return low, high
        centre = self.band_centre[layer]
        return centre - (centre - low) * factor, centre + (high - centre) * factor

    @torch.no_grad()
    def _track_band(self, layer: int, acts: torch.Tensor) -> None:
        """Move the layer's factor towards the one at which it keeps its budget on this batch. A value is kept at
        factor ``f`` when its distance from the neuron's median, in units of that side's half-band, is above ``f``;
        so the factor that keeps ``n`` values is the ``n``-th largest such distance. Nothing is trained."""
        values = acts[:, self.first:].float()
        low, high, centre = self.band_low[layer].float(), self.band_high[layer].float(), self.band_centre[layer].float()
        distance = torch.where(values > centre, (values - centre) / (high - centre).clamp_min(1e-12),
                               (centre - values) / (centre - low).clamp_min(1e-12)).flatten()
        n_tokens = values.shape[0] * values.shape[1]
        kept = max(1, round(self.cfg.mask.initial_active / self.n_layers * n_tokens))
        target = distance.topk(kept, sorted=False).values.min().double()
        if torch.isfinite(target):
            rate = self.cfg.mask.track
            self.band_track[layer] = ((1 - rate) * self.band_track[layer] + rate * target.to(self.band_track.device)).clamp_min(1e-8)

    CORRECTION = ("correction_weight", "correction_bias", "correction_recon", "correction_scale",
                  "correction_rank1_in", "correction_rank1_out")

    def param_groups(self, lr: float) -> list[dict]:
        """The optimiser's groups, each with its ``base_lr`` (the rate the schedule scales): one group at ``lr``,
        or with ``correction_lr`` the correction's parameters in a second group at that rate."""
        rate = self.cfg.correction_lr
        if rate is None:
            return [{"params": list(self.parameters()), "lr": lr, "base_lr": lr}]
        named = dict(self.named_parameters())
        correction = [p for n, p in named.items() if n in self.CORRECTION]
        rest = [p for n, p in named.items() if n not in self.CORRECTION]
        return [{"params": rest, "lr": lr, "base_lr": lr}, {"params": correction, "lr": rate, "base_lr": rate}]

    @torch.no_grad()
    def _track_cut(self, layer: int, deviation: torch.Tensor) -> None:
        """Move the layer's cut-off towards the one that keeps K / layers neurons a token on this batch (nothing
        about the selection is trained: the cut-off only follows the activations as the correction changes them)."""
        if self.cfg.mask.units != "layer_cut":
            raise ValueError("track_cut needs units: layer_cut")
        magnitude = deviation[:, self.first:].abs().flatten()
        n_tokens = deviation[:, self.first:].shape[0] * deviation[:, self.first:].shape[1]
        kept = max(1, round(self.cfg.mask.initial_active / self.n_layers * n_tokens))
        cut = magnitude.float().topk(kept, sorted=False).values.min()               # the smallest magnitude kept
        rate = self.cfg.mask.track_cut
        self.scale[layer] = ((1 - rate) * self.scale[layer] + rate * cut.to(self.scale.dtype)).clamp_min(1e-8)

    def _scale(self, layer: int) -> torch.Tensor:
        """What a layer's magnitudes are measured in: each neuron's scale, or with per-layer thresholds their mean."""
        if getattr(self.cfg.mask, "track_cut", None) is not None:
            return self.scale[layer].clone()       # a later layer's tracking writes into ``scale`` during the same pass
        return self.scale[layer].mean(-1, keepdim=True) if self.per_layer else self.scale[layer]

    @torch.no_grad()
    def _allocate(self, batches: list[torch.Tensor]) -> None:
        """The greedy split of the budget across layers, measured on the KL from the unmodified model."""
        from lsae.experiments.greedy import greedy_allocation

        hc = self.cfg.mask
        current = {"batch": batches[0]}

        def kl(allocation: list[int]) -> float:
            tokens, clean = current["batch"], self._greedy_clean
            self.greedy_k.copy_(torch.tensor(allocation, dtype=torch.long))
            masked = self.masked_logits(tokens)[0].log_softmax(-1)
            return float((clean.exp() * (clean - masked)).sum(-1)[:, self.first:].mean())

        def rotate(iteration: int) -> None:
            # one batch's clean output at a time: on Qwen2.5-0.5B each is over 1 GB, and 72 of them do not fit
            current["batch"] = batches[iteration % len(batches)]
            self._greedy_clean = None
            self._greedy_clean = forward(self.model, current["batch"]).logits.log_softmax(-1)

        start = [hc.k // self.n_layers] * self.n_layers
        allocation, self.greedy_history = greedy_allocation(
            kl, start, move=max(1, round(hc.move_share * hc.k / self.n_layers)), n_max=self.n_neurons,
            max_iterations=hc.max_iterations or 3 * self.n_layers, on_iteration=rotate)
        self._greedy_clean = None
        self.greedy_k.copy_(torch.tensor(allocation, dtype=torch.long))

    def _open_shift(self) -> float:
        hc = self.cfg.mask
        return hc.temperature * float(torch.log(torch.tensor(-hc.low / hc.high)))

    def expected_open(self) -> torch.Tensor:
        """Each hard-concrete gate's probability of being open, [layers, neurons]."""
        return torch.sigmoid(self.log_alpha - self._open_shift())

    def _static_keep(self) -> torch.Tensor:
        chosen = self.log_alpha.detach().flatten().topk(round(self.cfg.mask.initial_active)).indices
        return torch.zeros(self.n_layers * self.n_neurons, dtype=torch.bool, device=self.log_alpha.device).scatter_(
            0, chosen, True).view(self.n_layers, self.n_neurons)

    def averaged_threshold(self) -> torch.Tensor:
        """The mean of each threshold over the steps it was kept for."""
        if int(self.threshold_count) == 0:
            raise RuntimeError("no averaged threshold: the run kept none")
        return (self.threshold_sum / int(self.threshold_count)).to(self.threshold.dtype)

    @torch.no_grad()
    def load_mask(self, state: dict) -> None:
        """Another run's mask: its thresholds or gates, off values and scales; this run's correction, if it has
        one, and its own step count and averages start afresh. With ``init_correction`` the start's trained
        correction is taken over too."""
        own = {"steps", "threshold_sum", "threshold_count"}
        if not self.cfg.init_correction:
            own |= set(self.CORRECTION)
        mine = self.state_dict()
        # a start with no scales of its own (a top-k baseline) leaves this run's at 1, which is that top-k
        missing = sorted(set(mine) - set(state) - own - {"neuron_log_scale", "layer_log_shift", "split_mean"})
        if missing:
            raise ValueError(f"the checkpoint has no {missing}")
        for key, value in state.items():
            if key not in own and key in mine:
                mine[key].copy_(value)
        if not bool(self.prepared):
            raise ValueError("the checkpoint's mask was never prepared")

    def _require_prepared(self) -> None:
        if not bool(self.prepared):
            raise RuntimeError("call prepare before training or evaluating a neuron mask")

    # ------------------------------------------------------------------- the mask

    def _attribution(self, tokens: torch.Tensor) -> torch.Tensor:
        """``|a - b| * |dCE/da|`` on the unmodified model, [contexts, positions, layers, neurons]; the last position
        gets ``|a - b| / s`` instead. The derivative is the total one, through every later layer: a zero shift is
        added to each layer's activations and differentiated (until 18 Nov a detached copy cut the later MLPs out)."""
        values, shifts = {}, {}

        def shift(layer: int, acts: torch.Tensor) -> torch.Tensor:
            values[layer] = acts.detach()
            shifts[layer] = torch.zeros_like(acts, requires_grad=True)
            return acts + shifts[layer]

        with torch.enable_grad():
            logits = forward(self.model, tokens, mlp_post=shift).logits
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten(), reduction="none")
            total = torch.autograd.grad(loss.view(tokens.shape[0], -1)[:, self.first:].sum(),
                                        [shifts[layer] for layer in range(self.n_layers)])
        acts = torch.stack([values[layer] for layer in range(self.n_layers)], dim=2)
        grads = torch.stack(total, dim=2)
        magnitude = (acts - self.baseline).abs()
        score = magnitude * grads.abs()
        score[:, -1] = magnitude[:, -1] / self.scale
        return score

    def _pooled(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.cfg.mask.score == "attribution":
            score = self._attribution(tokens).flatten(2)
        else:
            with torch.no_grad():
                magnitude = (self._clean_activations(tokens) - self.baseline).abs()
                weighted = magnitude * self.out_norm if self.cfg.mask.score == "contribution" else magnitude / self.scale
                score = weighted.flatten(2)
        with torch.no_grad():
            chosen = score.topk(self.cfg.mask.k, dim=-1).indices
            return torch.zeros_like(score, dtype=torch.bool).scatter_(-1, chosen, True).view(
                *score.shape[:2], self.n_layers, self.n_neurons)

    def _mask_layer(self, layer: int, acts: torch.Tensor, pooled: torch.Tensor | None, training: bool,
                    counterfactual: torch.Tensor | None = None):
        """One layer's masked activations, the number kept per token, and which were kept. With ``counterfactual``
        (the layer's activations on another input, same shape) a dropped neuron takes that value instead of its off
        value; what is kept is decided as before."""
        out, count, keep = self._select(layer, acts, pooled, training, counterfactual)
        if self.cfg.correction == "recon_skip_rank1":
            # what the rank-1 term of this layer's correction reads (``_correct`` runs after this in the same pass):
            # per token and sign of the activation, the sum of p over the kept neurons of that sign
            p = self.correction_rank1_in[layer]
            held, value = keep.detach(), acts.detach()
            self._rank1_sums[layer] = torch.stack([(held & (value > 0)).to(p.dtype) @ p[0],
                                                   (held & (value < 0)).to(p.dtype) @ p[1]], dim=-1)
        return out, count, keep

    def _select(self, layer: int, acts: torch.Tensor, pooled: torch.Tensor | None, training: bool,
                counterfactual: torch.Tensor | None = None):
        kind = self.cfg.mask.kind
        off = self.baseline[layer]
        deviation = acts - off
        if counterfactual is not None:
            out, count, keep = self._select(layer, acts, pooled, training)
            if kind == "threshold" and training:
                ratio = self.kernel_ratio[layer] if hasattr(self, "kernel_ratio") else 1.0
                theta = self.threshold[layer] * self.gate_scale
                gate = step(deviation.abs() / self._scale(layer) * ratio, theta * ratio, self.cfg.mask.bandwidth)
                estimate = (acts - counterfactual) * gate
                value = torch.where(keep, acts, counterfactual)
                return value.detach() + estimate - estimate.detach(), count, keep
            if kind == "hard_concrete" and training:
                raise NotImplementedError("a hard-concrete mask is not trained with counterfactual off values")
            return torch.where(keep, acts, counterfactual), count, keep
        if kind == "threshold":
            if training and self.cfg.mask.track_cut is not None:
                self._track_cut(layer, deviation)
            magnitude = deviation.abs() / self._scale(layer)
            theta = self.threshold[layer]
            if self.use_averaged and not training:
                theta = self.averaged_threshold()[layer]
            if self.gate_scale != 1.0:
                theta = theta * self.gate_scale
            keep = magnitude.detach() > theta
            out = off + deviation * keep
            if not training:
                return out, keep.sum(-1).to(acts.dtype), keep
            # the value is exactly the inference one; the gradients are the estimators'
            bandwidth = self.cfg.mask.bandwidth
            if hasattr(self, "kernel_ratio"):   # a kernel of each neuron's own width, through the reference one
                ratio = self.kernel_ratio[layer]
                estimate = torch.sign(deviation) * self._scale(layer) / ratio * jumprelu(magnitude * ratio, theta * ratio, bandwidth)
                return out.detach() + estimate - estimate.detach(), step(magnitude * ratio, theta * ratio, bandwidth).sum(-1), keep
            estimate = torch.sign(deviation) * self._scale(layer) * jumprelu(magnitude, theta, bandwidth)
            return out.detach() + estimate - estimate.detach(), step(magnitude, theta, bandwidth).sum(-1), keep
        if kind == "band":
            if training and self.cfg.mask.track is not None:
                self._track_band(layer, acts.detach())
            low, high = self._band_edges(layer)
            keep = (acts.detach() < low) | (acts.detach() > high)
            return off + deviation * keep, keep.sum(-1).to(acts.dtype), keep
        if kind == "hard_concrete":
            if not training:
                keep = self._static_keep()[layer].expand_as(acts)
                return off + deviation * keep, keep.sum(-1).to(acts.dtype), keep
            hc = self.cfg.mask
            u = torch.rand_like(acts).clamp(1e-6, 1 - 1e-6)
            gate = torch.sigmoid((torch.log(u) - torch.log1p(-u) + self.log_alpha[layer]) / hc.temperature)
            z = (gate * (hc.high - hc.low) + hc.low).clamp(0.0, 1.0)
            expected = self.expected_open()[layer].sum().expand(acts.shape[:-1])
            return off + deviation * z, expected, z.detach() > 0
        if kind == "topk_scaled":
            hc = self.cfg.mask
            k = hc.k[layer]
            magnitude = deviation.detach().abs()
            log_scale = self.neuron_log_scale[layer]
            score = magnitude * log_scale.detach().exp()
            shift = self.layer_log_shift[layer] if hc.learn_split else None
            if shift is not None:
                k = self._split_count(layer, score, shift, training)
            top = score.topk(min(k + 1, self.n_neurons), dim=-1)
            keep = torch.zeros_like(acts, dtype=torch.bool).scatter_(-1, top.indices[..., :k], True)
            out = off + deviation * keep
            count = keep.sum(-1).to(acts.dtype)
            trained = log_scale.requires_grad or (shift is not None and shift.requires_grad)
            if not training or k == 0 or k >= self.n_neurons or not trained:
                return out, count, keep
            # the token's cut-off, halfway between the last score kept and the first dropped; a neuron is kept when
            # its magnitude over the cut-off is above 1 / scale, which is a threshold the kernel estimate applies to.
            # A layer's shift multiplies every score of the layer: it has the value 1 here (the cut-off already is
            # this batch's), and the same kernel gives it the gradient of letting more of the ranking in.
            cut = ((top.values[..., k - 1] + top.values[..., k]) / 2).clamp_min(1e-30).unsqueeze(-1)
            theta = torch.exp(-log_scale)
            if shift is not None:
                theta = theta * torch.exp(-(shift - shift.detach()))
            gate = step(magnitude / cut, theta, hc.bandwidth)
            estimate = deviation * gate
            if shift is not None:   # the count answers to the shift through the same kernel, so the multiplier can hold it
                count = count + gate.sum(-1) - gate.sum(-1).detach()
            return out.detach() + estimate - estimate.detach(), count, keep
        if kind == "topk_greedy":
            chosen = deviation.detach().abs().topk(int(self.greedy_k[layer]), dim=-1).indices
            keep = torch.zeros_like(acts, dtype=torch.bool).scatter_(-1, chosen, True)
            return off + deviation * keep, keep.sum(-1).to(acts.dtype), keep
        if kind == "topk_layer":
            how = self.cfg.mask.score
            score = deviation.detach().abs()
            if how == "contribution":
                score = score * self.out_norm[layer]
            elif how == "inverse":
                score = -score
            elif how == "absolute":  # the activation's own size, not its distance from the off value
                score = acts.detach().abs()
            elif how == "random":  # the same draw for the same seed, layer and batch
                generator = torch.Generator().manual_seed(self.cfg.mask.seed * 1_000_003 + layer * 7919 + self._batch_key)
                score = torch.rand(score.shape, generator=generator).to(score.device)
            chosen = score.topk(self.cfg.mask.k[layer], dim=-1).indices
            keep = torch.zeros_like(acts, dtype=torch.bool).scatter_(-1, chosen, True)
        else:
            keep = pooled[:, :, layer]
        return off + deviation * keep, keep.sum(-1).to(acts.dtype), keep

    def split_counts(self) -> list[int]:
        """The whole number of neurons each layer keeps at inference: the running means of the layers' counts in
        training, in proportion, summing to sum(k) exactly (the largest remainders are rounded up)."""
        total = sum(self.cfg.mask.k)
        mean = self.split_mean.clamp_min(0)
        scaled = mean * total / mean.sum().clamp_min(1e-30)
        whole = scaled.floor().long()
        short = total - int(whole.sum())
        order = (scaled - whole).argsort(descending=True)
        whole[order[:short]] += 1
        return [min(self.n_neurons, int(v)) for v in whole]

    @torch.no_grad()
    def _split_count(self, layer: int, score: torch.Tensor, shift: torch.Tensor, training: bool) -> int:
        """How many of its ranking a layer keeps. In training: the mean, over the batch's scored tokens, of how
        many scores times the layer's shift clear the token's cut-off at the starting count; that mean also
        updates the running mean inference uses. At inference: the layer's entry of ``split_counts``."""
        if not training:
            return self.split_counts()[layer]
        k0 = self.cfg.mask.k[layer]
        if k0 == 0 or k0 >= self.n_neurons:
            return k0
        top = score.topk(k0 + 1, dim=-1).values
        cut0 = ((top[..., k0 - 1] + top[..., k0]) / 2).unsqueeze(-1)
        cleared = (score * shift.exp() > cut0).sum(-1).double()[:, self.first:].mean()
        decay = self.cfg.mask.split_decay
        self.split_mean[layer] = decay * self.split_mean[layer] + (1 - decay) * cleared
        return max(0, min(self.n_neurons, int(round(float(cleared)))))

    def _run(self, tokens: torch.Tensor, training: bool, counterfactual: torch.Tensor | None = None):
        """Masked forward pass: logits, per-layer counts ([contexts, positions] each) and keep masks. With
        ``counterfactual`` tokens of the same shape, dropped neurons take their activations on those tokens."""
        self._require_prepared()
        patched = None
        if counterfactual is not None:
            with torch.no_grad():
                patched = self._clean_activations(counterfactual)
        self._batch_key = int(tokens.long().sum()) % 1_000_000_007 if getattr(self.cfg.mask, "score", None) == "random" else 0
        pooled = self._pooled(tokens) if self.cfg.mask.kind == "topk_pooled" else None
        counts, kept = [], []

        home = self.baseline.device      # a trained copy spread over several cards hands each layer's activations over

        def mask(layer: int, acts: torch.Tensor) -> torch.Tensor:
            out, count, keep = self._mask_layer(layer, acts.to(home), pooled, training,
                                                None if patched is None else patched[:, :, layer])
            counts.append(count)
            kept.append(keep)
            return out.to(acts.device)

        correct = self._correct if self.cfg.correction is not None else None
        logits = forward(self.masked_model, tokens, mlp_post=mask, mlp_out=correct).logits.to(home)
        return logits, counts, kept

    def _matrix(self, name: str, layer: int) -> torch.Tensor:
        """A layer's matrix of the correction. With ``slice_gradients``, in a pass that will be differentiated, its
        gradient goes straight into the stacked parameter's ``.grad`` (see ``_SliceGradient``)."""
        parameter = getattr(self, name)
        if not (self.cfg.slice_gradients and torch.is_grad_enabled() and parameter.requires_grad):
            return parameter[layer]
        if getattr(self, "_anchor", None) is None or self._anchor.device != parameter.device:
            self._anchor = torch.zeros((), device=parameter.device, requires_grad=True)
        return _SliceGradient.apply(parameter.detach()[layer], self._anchor, [parameter], layer)

    def _correct(self, layer: int, mlp_in: torch.Tensor, written: torch.Tensor) -> torch.Tensor:
        if self.cfg.correction in self.REMIXED:
            written = written @ self._matrix("correction_recon", layer)
        if self.cfg.correction == "scale":
            written = written * self.correction_scale[layer]
        elif self.cfg.correction != "recon":
            written = written + mlp_in @ self._matrix("correction_weight", layer)
        if self.cfg.correction == "recon_skip_rank1":
            written = written + self._rank1_sums[layer] @ self.correction_rank1_out[layer]
        return written + self.correction_bias[layer]

    @torch.no_grad()
    def kept(self, tokens: torch.Tensor, counterfactual: torch.Tensor | None = None) -> torch.Tensor:
        """Which neurons the mask keeps, as used at inference: [contexts, positions, layers, neurons]."""
        _, _, kept = self._run(tokens, training=False, counterfactual=counterfactual)
        return torch.stack(kept, dim=2)

    @torch.no_grad()
    def masked(self, tokens: torch.Tensor, counterfactual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Logits, kept counts [contexts, positions, layers] and keep masks [contexts, positions, layers, neurons]."""
        logits, counts, kept = self._run(tokens, training=False, counterfactual=counterfactual)
        return logits, torch.stack(counts, dim=-1), torch.stack(kept, dim=2)

    @torch.no_grad()
    def masked_logits(self, tokens: torch.Tensor, counterfactual: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Logits of the masked model and the number of kept neurons, [contexts, positions, layers]."""
        logits, counts, _ = self._run(tokens, training=False, counterfactual=counterfactual)
        return logits, torch.stack(counts, dim=-1)

    def training_step(self, tokens: torch.Tensor, counterfactual: torch.Tensor | None = None,
                      positions: slice | None = None) -> StepOutput:
        """``counterfactual``: dropped neurons take their activations on these tokens. ``positions``: the positions
        whose KL is the loss (every scored one if not given; the last one, for a task read at its answer)."""
        if self.layerwise:
            if counterfactual is not None or positions is not None:
                raise ValueError("a layerwise run (loss: fvu) has no counterfactual inputs and no positions of its own")
            return self._layerwise_step(tokens)
        reconstruct = self.cfg.loss == "fvu_plus_matched_kl"
        with torch.no_grad():
            if reconstruct:
                points = {(layer, point) for layer in range(self.n_layers) for point in ("mlp_post", "ln2_normalized", "mlp_out")}
                unmodified = forward(self.model, tokens, capture=points)
                clean = unmodified.logits.log_softmax(-1)
            else:
                clean = forward(self.model, tokens).logits.log_softmax(-1)
            if self.cfg.mask.kind == "threshold" and self.cfg.instrument:
                self.before_step.copy_(self.threshold)
        logits, counts, _ = self._run(tokens, training=True, counterfactual=counterfactual)
        masked = logits.log_softmax(-1)
        kl = (clean.exp() * (clean - masked)).sum(-1)[:, positions if positions is not None else slice(self.first, None)]
        loss = kl
        if self.cfg.kl_clip_quantile is not None and self.cfg.kl_clip_quantile < 1.0:
            cap = torch.quantile(kl.detach().flatten().float(), self.cfg.kl_clip_quantile)
            loss = kl.clamp(max=cap)
        extra = {}
        if reconstruct:
            fvu = self._reconstruction(unmodified.captured)
            weight = fvu.detach() / kl.detach().mean().clamp_min(1e-12)
            loss = fvu + weight * loss.mean()
            extra = {"fvu": float(fvu), "kl_weight": float(weight)}
        per_layer = [c[:, self.first:].flatten() for c in counts]
        total = torch.stack(per_layer).sum(0)
        named = {"active": Count(ste=total, hard=total.detach())}
        # each scored token's KL, for a multiplier that follows it (fixed-KL task of 3 Dec, step 6: the count's
        # penalty adapted until the KL meets a target); no gradient through it
        named["kl"] = Count(ste=kl.detach().flatten(), hard=kl.detach().flatten())
        metrics = {"kl": float(kl.mean()), "active": float(total.detach().mean()), **extra}
        for layer, count in enumerate(per_layer):
            named[f"active_l{layer}"] = Count(ste=count, hard=count.detach())
            metrics[f"active_l{layer}"] = float(count.detach().mean())
        zero = torch.zeros((), device=kl.device, dtype=kl.dtype)
        return StepOutput(task_loss=loss.mean(), aux_loss=zero, counts=named, acts=None, metrics=metrics,
                          n_tokens=kl.numel())

    def _reconstruction(self, captured: dict) -> torch.Tensor:
        """Mean over layers of each layer's FVU with that layer alone replaced: the mask applied to the unmodified
        model's activations, the output projection, the correction on the unmodified MLP input, against the
        unmodified MLP output, over the scored positions. FVU = squared error / squared deviation from the batch's
        mean output (both summed over tokens and dimensions)."""
        fvus = []
        scored = slice(self.first, None)
        for layer in range(self.n_layers):
            with torch.no_grad():
                sparse = self._mask_layer(layer, captured[layer, "mlp_post"], None, training=False)[0]
                mlp = self.model.blocks[layer].mlp
                written = sparse @ mlp.W_out.float() + mlp.b_out.float()
                target = captured[layer, "mlp_out"][:, scored]
                variance = (target - target.mean((0, 1))).pow(2).sum()
            out = self._correct(layer, captured[layer, "ln2_normalized"], written)[:, scored]
            fvus.append((out - target).pow(2).sum() / variance.clamp_min(1e-12))
        return torch.stack(fvus).mean()

    # ------------------------------------------------------------- one layer at a time

    LAYER_POINTS = ("mlp_post", "ln2_normalized", "mlp_out")

    def layer_budget(self, layer: int) -> float:
        """The number of neurons a layer is to keep per token: its k, or its share of a threshold mask's budget."""
        if self.cfg.mask.kind == "topk_layer":
            return float(self.cfg.mask.k[layer])
        return float(self.cfg.mask.initial_active) / self.n_layers   # a threshold or a band mask

    def capture_layers(self, tokens: torch.Tensor, layers: list[int] | None = None) -> dict:
        """The unmodified model's neuron activations, MLP inputs and MLP outputs at ``layers`` (this run's if not
        given); the model is run only as far as the last of them."""
        layers = self.layers if layers is None else layers
        points = {(layer, point) for layer in layers for point in self.LAYER_POINTS}
        with torch.no_grad():
            return forward(self.model, tokens, capture=points, logits=False).captured

    def reconstruct_layer(self, layer: int, captured: dict, training: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """What the sparse layer writes with that layer alone replaced, and the number of neurons kept per token:
        the mask on the unmodified activations, the model's output projection, the correction on the unmodified
        MLP input. [contexts, positions, d_model] and [contexts, positions]. In training the thresholds get their
        gradient through the estimators, and a tracked cut-off follows the batch."""
        self._require_prepared()
        self._batch_key = 0
        sparse, count, _ = self._mask_layer(layer, captured[layer, "mlp_post"], None, training=training)
        mlp = self.model.blocks[layer].mlp
        written = sparse @ mlp.W_out.float() + mlp.b_out.float()
        return self._correct(layer, captured[layer, "ln2_normalized"], written), count

    def _layerwise_step(self, tokens: torch.Tensor) -> StepOutput:
        """Reconstruction alone, each layer by itself: the sum over this run's layers of the layer's FVU (as in
        ``_reconstruction``, but the mask is trained through it too). The counts are the layers' own."""
        captured = self.capture_layers(tokens)
        if self.cfg.mask.kind == "threshold" and self.cfg.instrument:
            with torch.no_grad():
                self.before_step.copy_(self.threshold)
        scored = slice(self.first, None)
        fvus, per_layer, named, metrics = [], [], {}, {}
        for layer in self.layers:
            out, count = self.reconstruct_layer(layer, captured, training=True)
            target = captured[layer, "mlp_out"][:, scored]
            variance = (target - target.mean((0, 1))).pow(2).sum()
            fvu = (out[:, scored] - target).pow(2).sum() / variance.clamp_min(1e-12)
            count = count[:, scored].flatten()
            fvus.append(fvu)
            per_layer.append(count)
            named[f"active_l{layer}"] = Count(ste=count, hard=count.detach())
            metrics[f"active_l{layer}"] = float(count.detach().mean())
            metrics[f"fvu_l{layer}"] = float(fvu)
        total = torch.stack(per_layer).sum(0)
        named["active"] = Count(ste=total, hard=total.detach())
        loss = torch.stack(fvus).sum()
        metrics = {"fvu": float(loss) / len(self.layers), "active": float(total.detach().mean()), **metrics}
        zero = torch.zeros((), device=loss.device, dtype=loss.dtype)
        return StepOutput(task_loss=loss, aux_loss=zero, counts=named, acts=None, metrics=metrics, n_tokens=total.numel())

    # ------------------------------------------------------- around the optimiser

    @torch.no_grad()
    def after_optimizer_step(self) -> None:
        if self.cfg.mask.kind == "threshold":
            self.threshold.clamp_(min=0.0)
            if self.cfg.instrument:
                with torch.no_grad():
                    move = self.threshold - self.before_step   # before_step was set at the start of this step
                    self.path_length += move.abs()
                    self.reversals += ((move * self.last_move) < 0).to(move.dtype)
                    self.last_move.copy_(move)
            start = self.cfg.mask.average_from_step
            if start is not None and int(self.steps) >= start:
                self.threshold_sum += self.threshold.double()
                self.threshold_count += 1
        self.steps += 1

    def pop_window_stats(self) -> dict[str, float]:
        return {}
