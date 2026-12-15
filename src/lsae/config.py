"""The schema of a run. One YAML file is one run and holds every setting.

Unknown keys are errors and nothing an arm could vary has a default, so a misspelt or
forgotten setting stops the run instead of changing it silently.
"""

from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


TOY_MODEL = "toy-xor-and"  # the hand-built model of T5; every other name is a TransformerLens model


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RunSection(Strict):
    name: str  # also the run directory under out_dir
    test: str  # t1 ... t5, smoke
    arm: str
    seed: int
    out_dir: str
    device: Literal["cpu", "cuda", "mps"]
    # A finished run's directory: its checkpoint's dictionary is where this run starts, scales included,
    # and nothing is fitted or calibrated again. Added for the plan of 2026-11-14; absent before.
    init_from: str | None = None


class ModelSection(Strict):
    name: str  # TransformerLens name
    # large models, 9 Dec: the frozen model's precision, e.g. "bfloat16" (the precision Qwen3's weights are released
    # in); everything trained stays in single precision. Absent: single precision, unless LSAE_MODEL_DTYPE names one
    # (how the first Qwen3-14B runs were given it).
    dtype: str | None = None


class SiteSection(Strict):
    """What the encoder reads and what the decoder predicts. Equal for an SAE."""

    input: str
    target: str


class DataSection(Strict):
    token_file: str  # .npy, int32, shape [contexts, context length]
    token_sha256: str | None = Field(pattern=r"^[0-9a-f]{64}$")  # the run refuses any other file; None: not checked
    train: tuple[int, int]  # row ranges [start, stop)
    val: tuple[int, int]
    test: tuple[int, int]
    batch_contexts: int
    drop_first_position: bool
    order_seed: int | None  # permutes the training contexts; None keeps file order
    # improvement loop, Amendment 1 (28 Nov): further training rows after the validation and test rows of a file that
    # was extended at its end, read together with ``train`` as one pool. Absent in every run before.
    train_more: tuple[int, int] | None = None
    # A file of the input site's activations for the train split (scripts/cache_activations.py), read
    # in place of running the model. Added for the small-scale screens; absent in every run before.
    activation_cache: str | None = None

    @model_validator(mode="after")
    def _splits_are_disjoint(self):
        spans = sorted([self.train, self.val, self.test] + ([self.train_more] if self.train_more is not None else []))
        for (_, stop), (start, _) in zip(spans, spans[1:]):
            if start < stop:
                raise ValueError("data splits overlap")
        return self


class ToyDataSection(Strict):
    """The toy model's data: all sixteen inputs, every step."""

    kind: Literal["toy"]
    steps: int


class BatchTopKWarmStart(Strict):
    """The first ``steps`` steps select like BatchTopK; the thresholds then all start at its running threshold."""

    k: int
    steps: int
    threshold_momentum: float


class JumpReLUActivation(Strict):
    kind: Literal["jumprelu"]
    bandwidth: float
    initial_threshold: float  # used as is when there is no calibration
    # The two below were added for the small-scale screen and are absent in every run before it.
    pre_gradient: bool = False  # the gate's kernel gradient also goes to the pre-activations
    warm_start: BatchTopKWarmStart | None = None
    # The two below make the tanh-penalty recipe (Conerly et al., "Dictionary learning optimization techniques",
    # Circuits Updates January 2025) and were added for the plan of 2026-11-14; absent before.
    tanh_scale: float | None = None  # the count the penalty sees is sum_i tanh(tanh_scale * a_i); decoder rows have unit norm here
    preact_coefficient: float | None = None  # adds coefficient * sum_i relu(theta_i - z_i), averaged over tokens, to the loss


class HardConcreteActivation(Strict):
    """A stochastic gate per latent and token (Louizos et al. 2018, arXiv 1712.01312), opened by z - threshold.

    While training, ``gate = clamp(sigmoid((log u - log(1 - u) + (z - theta) / temperature) / beta) * (r - l) + l, 0, 1)``
    with u uniform and (l, r) the stretch; at inference the noise is dropped. The count the
    penalty sees is the expected number of open gates, which is differentiable.
    """

    kind: Literal["hard_concrete"]
    temperature: float  # in units of the pre-activation
    beta: float
    stretch: tuple[float, float]
    initial_threshold: float
    # False: the count's gradient goes to the thresholds only, as JumpReLU's does. Added after the
    # first hard-concrete runs of the screen; absent, and so True, in those.
    penalty_to_encoder: bool = True


class NormalisedDualStep(Strict):
    """A dual step in units of the count's own response to the threshold (plan of 2026-11-14, component A).

        e_b   = [L0(theta / probe) - L0(theta * probe)] / (2 ln(probe) L0(theta))      on the batch
        e     = running mean of e_b, clamped
        theta <- theta * exp((gain / e) * clip(log(L0 / k), -1, 1))

    e is the elasticity of the count to the threshold, so a gain of 1 with e = e_b is one Newton step in
    log-log coordinates. With nothing active e_b is undefined and is left out of the mean; until a first
    value exists e is taken as 1.
    """

    gain: float
    elasticity_decay: float = 0.99
    probe: float = 1.05
    elasticity_clamp: tuple[float, float] = (0.5, 50.0)


class BatchTopKHandOver(Strict):
    """The first ``steps`` steps select like BatchTopK; the threshold then starts at the running geometric
    mean of the batch's cut (plan of 2026-11-14, component B). The elasticity is measured at the cut meanwhile."""

    steps: int
    decay: float = 0.99


class GlobalThresholdActivation(Strict):
    """One threshold for every latent, moved by dual ascent on the count; no estimator and no penalty term.

    With ``step_size``, after each training step ``theta <- theta * exp(step_size * clip((L0 - k) / k, -1, 1))``.
    With ``normalised``, the step is ``NormalisedDualStep``'s. The gate is ``relu(z) * (z > theta)`` in training
    and at inference alike, and the loss is the reconstruction alone.
    Suggested by the lead author on 2026-11-13; the clip is added so that a dense start moves it gradually.
    """

    kind: Literal["global_threshold"]
    k: int
    initial_threshold: float
    step_size: float | None = None
    # The three below were added for the plan of 2026-11-14 and are absent in every run before it.
    normalised: NormalisedDualStep | None = None
    hand_over: BatchTopKHandOver | None = None
    start_at_first_cut: bool = False  # the threshold starts at the smallest value BatchTopK would keep on the first batch
    # The threshold that ships: the geometric mean of the threshold over the training steps from this one on
    # (counted over the dictionary's whole life), used at inference in place of its last value. Decided by the lead
    # author on 2026-11-15 after stage 2 of the plan of 2026-11-14; None, and so the last value, before.
    average_from_step: int | None = None

    @model_validator(mode="after")
    def _one_kind_of_step(self):
        if (self.step_size is None) == (self.normalised is None):
            raise ValueError("a global threshold takes a fixed step (step_size) or a normalised one, not both or neither")
        if self.hand_over is not None and self.start_at_first_cut:
            raise ValueError("a hand-over sets the threshold when it ends; it is not combined with a start at the first cut")
        return self


class HybridActivation(Strict):
    """Per-latent thresholds free to move while the budget is held (plan of 2026-11-14, component C).

        theta_i = scale * theta0_i * exp(delta_i)        theta0 from the checkpoint the run starts from
        g = d loss / d delta,  c = d L0 / d delta        both through the JumpReLU estimator, on the same batch
        multiplier = max(0, -(g . c) / (c . c))
        delta <- optimiser step on g + multiplier * c    so that a step along it cannot add activations
        delta <- delta - mean(delta), and the mean goes into log(scale)
        log(scale) <- the normalised dual step, with L0 under the full gate

    With ``free`` false the offsets stay at zero and only the common scale moves.
    """

    kind: Literal["hybrid"]
    k: int
    bandwidth: float
    initial_threshold: float  # theta0 when the run does not start from a checkpoint
    normalised: NormalisedDualStep
    free: bool = True
    # The threshold that ships: the geometric mean of the thresholds' common scale over the training steps from this one on
    # (counted over the dictionary's whole life), used at inference in place of its last value. Decided by the lead
    # author on 2026-11-15 after stage 2 of the plan of 2026-11-14; None, and so the last value, before.
    average_from_step: int | None = None


class ReLUActivation(Strict):
    """No gate: the penalty acts on a surrogate of the count, the sum of activations or of their tanh."""

    kind: Literal["relu"]
    surrogate: Literal["l1", "tanh"]
    tanh_scale: float


class TopKActivation(Strict):
    kind: Literal["topk"]
    k: int


class BatchTopKActivation(Strict):
    kind: Literal["batchtopk"]
    k: int
    threshold_momentum: float
    threshold_start_step: int


Activation = Annotated[
    JumpReLUActivation | TopKActivation | BatchTopKActivation | HardConcreteActivation | ReLUActivation
    | GlobalThresholdActivation | HybridActivation,
    Field(discriminator="kind"),
]


class NormaliseSection(Strict):
    # unit_mean_sq: divide by sqrt(E||x||^2).  mean_norm_sqrt_d: scale so E||x|| = sqrt(d).
    kind: Literal["unit_mean_sq", "mean_norm_sqrt_d", "none"]
    batches: int


class ReconSection(Strict):
    space: Literal["raw", "normalised"]
    reduction: Literal["mean", "sum"]  # over dimensions; always a mean over tokens
    # A constant the loss is multiplied by. A multiplier's step and cap are in units of the loss, so
    # the small-scale screen uses this to give another model's loss the scale T1's had. Absent before it.
    scale: float = 1.0


class DivergenceSection(Strict):
    """Train against the model's own output as well as the activation (plan of 2026-11-14, component D):

        loss = 0.5 * (error + alpha * KL),   alpha = stopgrad(error / (KL + 1e-8))

    with ``error`` the reconstruction loss as configured and KL(model || model with the reconstruction spliced in
    at the site) of the next-token distribution, averaged over every replaced position. The balance per batch is
    that of arXiv 2503.17272.
    """

    kind: Literal["balanced_kl"]


class CalibrationSection(Strict):
    target_l0: float
    batches: int
    min_threshold: float


class AuxSection(Strict):
    k: int
    coefficient: float
    dead_tokens: int


class DictionarySection(Strict):
    kind: Literal["dictionary"]
    n_latents: int
    activation: Activation
    pre_bias: bool  # subtract the decoder bias from the encoder input
    tied_init: bool  # encoder starts as the decoder's transpose
    normalise: NormaliseSection
    recon: ReconSection
    calibration: CalibrationSection | None
    aux: AuxSection | None
    # Where the decoder bias starts: at zero, as in the paper's code, or at the mean of the
    # (normalised) targets in the batches the scales are fitted on. Added after T1's first
    # runs; the default is what every run before it did.
    bias_init: Literal["zeros", "mean"] = "zeros"
    divergence: DivergenceSection | None = None  # added for the plan of 2026-11-14; absent before
    # layerwise comparison with transcoders, 12 Dec: an affine skip from the input, y' = a W_dec + b_dec + x' W_skip
    # with W_skip from zero (skip transcoders: Paulo et al., arXiv 2501.18823; Gemma Scope 2's technical paper,
    # section 2.2). x' is the normalised input, without the pre-encoder bias. Absent in every run before.
    skip: bool = False
    # the fair transcoder of 13 Dec: "mean" subtracts a bias from the normalised input before the encoder, started
    # at the mean input of the batches the scales are fitted on and trained. An SAE's ``pre_bias`` does this with
    # its decoder bias; a transcoder's output bias is in another space, so it needs its own. Without it the quick
    # test's transcoders lost a third of their latents at layer 12, their pre-activations negative on every token.
    input_bias: Literal["none", "mean"] = "none"

    @model_validator(mode="after")
    def _one_bias_before_the_encoder(self):
        if self.pre_bias and self.input_bias != "none":
            raise ValueError("pre_bias already subtracts a bias from the input; input_bias is for a dictionary without it")
        if self.input_bias == "mean" and self.normalise.kind == "none" :
            raise ValueError("input_bias: mean is measured on the batches the scales are fitted on; set normalise")
        return self

    @model_validator(mode="after")
    def _calibration_needs_thresholds(self):
        if self.calibration is not None and self.activation.kind != "jumprelu":
            raise ValueError("calibration sets thresholds; only the jumprelu activation has them")
        if self.calibration is not None and getattr(self.activation, "warm_start", None) is not None:
            raise ValueError("a warm start sets the thresholds when it ends; it is not combined with calibration")
        return self


class HingePenalty(Strict):
    kind: Literal["hinge"]
    rho: float


class LinearPenalty(Strict):
    kind: Literal["linear"]


class QuadraticTargetPenalty(Strict):
    kind: Literal["quadratic_target"]


class RelativePenalty(Strict):
    """The coefficient times the signed relative distance from the target: the term of an equality constraint."""

    kind: Literal["relative"]


Penalty = Annotated[HingePenalty | LinearPenalty | QuadraticTargetPenalty | RelativePenalty, Field(discriminator="kind")]


class LayerTopKActivation(Strict):
    kind: Literal["layer_topk"]
    k: int  # latents kept per token in every layer
    warmup_from: int | None  # the budget starts here and falls linearly to k; None for no warm-up
    warmup_steps: int


class CrossLayerTopKActivation(Strict):
    kind: Literal["cross_layer_topk"]
    k: int  # latents kept per token over all layers
    warmup_from: int | None
    warmup_steps: int


class CrossLayerBatchTopKActivation(Strict):
    """Cross-layer BatchTopK (arXiv 2611.09233, section 4.2): one budget of k per token spent over all layers and all
    tokens of the batch, ranked by the same score. From ``threshold_from_step`` on, each latent's smallest surviving
    activation is averaged over batches: the per-latent threshold the paper uses at inference."""

    kind: Literal["cross_layer_batchtopk"]
    k: int
    warmup_from: int | None
    warmup_steps: int
    threshold_from_step: int


class CrossLayerThresholdActivation(Strict):
    """One threshold on that score for every latent of every layer, in training and at inference: the normalised dual
    step on the total count, started from cross-layer BatchTopK's cut (plan of 2026-11-14, stage 5). While the
    budget is scheduled, the count it is held to is the scheduled one."""

    kind: Literal["cross_layer_threshold"]
    k: int
    warmup_from: int | None
    warmup_steps: int
    initial_threshold: float
    normalised: NormalisedDualStep
    hand_over: BatchTopKHandOver
    # The threshold that ships: the geometric mean of the threshold over the training steps from this one on
    # (counted over the dictionary's whole life), used at inference in place of its last value. Decided by the lead
    # author on 2026-11-15 after stage 2 of the plan of 2026-11-14; None, and so the last value, before.
    average_from_step: int | None = None


class PooledAuxK(Strict):
    """Dead latents, chosen by one top-k over all layers, reconstruct the error left by the live ones."""

    kind: Literal["auxk"]
    k: int
    coefficient: float
    dead_tokens: int


class PreActivationAux(Strict):
    """Pre-activations below their threshold are pulled up, weighted by the latent's decoder norm."""

    kind: Literal["preact"]
    coefficient: float


class CLTSection(Strict):
    """One encoder per layer on the MLP's input; each latent writes to the MLP outputs of its own and later layers."""

    kind: Literal["clt"]
    n_latents: int  # per layer
    cross_layer: bool  # False: a latent writes to its own layer only (per-layer transcoders, trained jointly)
    bias: bool
    activation: Annotated[JumpReLUActivation | LayerTopKActivation | CrossLayerTopKActivation
                          | CrossLayerBatchTopKActivation | CrossLayerThresholdActivation,
                          Field(discriminator="kind")]
    normalise: NormaliseSection  # one scale per layer for inputs and one for targets
    aux: Annotated[PooledAuxK | PreActivationAux, Field(discriminator="kind")] | None
    tanh_scale: float | None  # when set, also report the tanh measures of activation times decoder norm
    dead_tokens: int  # a latent is reported dead after this many tokens without firing

    @model_validator(mode="after")
    def _the_screen_variants_are_for_one_dictionary(self):
        act = self.activation
        if act.kind == "jumprelu" and (act.pre_gradient or act.warm_start is not None or act.tanh_scale is not None
                                       or act.preact_coefficient is not None):
            raise ValueError("pre_gradient, warm_start, tanh_scale and preact_coefficient are for a single dictionary; "
                             "a transcoder has its own tanh measures and pre-activation loss")
        return self


class ThresholdMask(Strict):
    kind: Literal["threshold"]
    bandwidth: float  # width of the rectangle kernel, in units of each neuron's mean absolute activation
    initial_active: float  # thresholds start at per-neuron percentiles giving about this many active neurons per token
    # added for the plan of 2026-11-17; absent, and so a threshold per neuron and no average, in every run before
    per: Literal["neuron", "layer"] = "neuron"  # one threshold per neuron, or one per layer in units of the layer's mean magnitude
    average_from_step: int | None = None  # keep the mean of each threshold after every step from this one
    # a candidate fix of the plan of 23 Nov (cause 2): each neuron's kernel width is set, when the thresholds are, so
    # that this share of its calibration tokens lie inside the kernel; ``bandwidth`` is then only a reference width
    band_share: float | None = Field(None, gt=0, lt=1)
    # improvement loop of 27 Nov: what a neuron's magnitude is measured in. "neuron": its own mean magnitude, so every
    # neuron starts kept on the same share of tokens (every run before). "layer_cut": the layer's cut-off, so the
    # mask starts as a magnitude cut-off per layer and every threshold starts at 1.
    units: Literal["neuron", "layer_cut"] = "neuron"
    # Amendment 2 of 28 Nov (the variable-count baseline): with ``units: layer_cut``, each training step moves the
    # layer's cut-off this share of the way to the cut-off that keeps the layer's share of the batch's (token, neuron)
    # pairs. An untrained cut-off otherwise drifts to twice K as the correction trains (measured on both models).
    track_cut: float | None = Field(None, gt=0, le=1)


class TopKLayerMask(Strict):
    kind: Literal["topk_layer"]
    k: list[int]  # neurons kept per token, one entry per layer
    # ranked by magnitude, or by magnitude times the norm of the neuron's output weights (added
    # after T3's first runs; absent, and so "magnitude", in every run before)
    # "random" and "inverse" (k at random, the k smallest) added for the plan of 2026-11-17, as references
    # "absolute" (27 Nov): ranked by |activation| itself, as Shabalin and Piotrowski describe their top-k, whatever the
    # off value; "magnitude" ranks by the distance from the off value, so the two agree only with off_value zero
    score: Literal["magnitude", "contribution", "random", "inverse", "absolute"] = "magnitude"
    seed: int = 0  # for "random"


class TopKScaledMask(Strict):
    """Per-layer top-k on ``scale_i * |a_i - b_i|`` with one trained scale per neuron (its log, started at 0) (the improvement
    loop of 27 Nov, lead a): with every scale at 1 it is ``topk_layer`` exactly, and it keeps exactly k per token
    and layer whatever the scales are. A scale's gradient is the kernel estimate of the threshold masks, taken on
    the magnitude over the token's own cut-off."""

    kind: Literal["topk_scaled"]
    k: list[int]  # neurons kept per token, one entry per layer
    bandwidth: float = Field(0.2, gt=0)  # kernel width, as a share of the token's cut-off
    # Amendment 1 of the improvement loop, candidates D1 and D2. ``learn_split``: one trained shift a layer moves
    # that layer's count (how many of its ranking it keeps, the same number at every token of a batch), and an
    # objective term on "active" holds the total; at inference the counts are whole numbers that sum to sum(k), so
    # the count is exact at every token. With every shift and scale at their start it is ``topk_layer`` with k.
    # ``learn_scale: false`` leaves the per-neuron scales at 1: the learned split alone (D2).
    learn_split: bool = False
    learn_scale: bool = True
    split_decay: float = Field(0.99, ge=0, lt=1)  # the running mean of each layer's count that inference rounds


class TopKPooledMask(Strict):
    kind: Literal["topk_pooled"]
    k: int  # neurons kept per token over all layers
    # ranked on magnitude divided by each neuron's scale, or on magnitude times the norm of its output weights
    # "attribution" (plan of 2026-11-17): magnitude times the size of the clean model's next-token loss gradient
    score: Literal["scaled", "contribution", "attribution"] = "scaled"


class TopKGreedyMask(Strict):
    """Per-layer top-k whose split of the budget across layers is found greedily on calibration batches (TEAL style;
    plan of 2026-11-17): ``lsae.experiments.greedy``."""

    kind: Literal["topk_greedy"]
    k: int  # neurons kept per token over all layers; the start gives each layer k / layers
    move_share: float  # each move is this share of k / layers, at least one neuron
    greedy_batches: int  # training batches the moves are measured on, one per iteration in rotation
    max_iterations: int | None = None  # 3 x layers if not given


class HardConcreteMask(Strict):
    """One hard-concrete gate per neuron, the same at every token (Louizos et al. 2018); plan of 2026-11-17."""

    kind: Literal["hard_concrete"]
    initial_active: float  # the expected number of open gates at the start
    low: float = -0.1
    high: float = 1.1
    temperature: float = 2 / 3
    initial_log_alpha: float | None = None  # every gate starts here (10: all open, as Edge Pruning's code does)


class BandMask(Strict):
    """The percentile-band mask of the Goodfire report "Neurons as an Interpretable Basis" (Tigges et al., 10 Nov 2026;
    published baselines, 13 Dec): each neuron has a band between two of its own percentiles, symmetric in
    percentile rank around its median and computed on the signed activations of the unmodified model on the
    calibration contexts. An activation inside the band (or on an edge) takes the neuron's off value; one outside is
    kept as it is. Nothing about it is trained. With a kept share ``f = initial_active / (layers * neurons)`` the
    band runs from the ``f / 2`` percentile to the ``1 - f / 2`` percentile, so every neuron is kept on ``f`` of the
    calibration tokens and every layer keeps ``initial_active / layers`` neurons a token there."""

    kind: Literal["band"]
    initial_active: float  # kept neurons per token over all layers, on the unmodified model's calibration tokens
    # Not in the source (15 Dec). The bands are fitted on the unmodified model; with every layer masked and a
    # correction training, a layer keeps up to six times its budget (Qwen3-8B), so the correction trains at a count
    # it is not scored at. With ``track`` every layer's bands are widened or narrowed around their medians by one
    # factor a layer that follows the batch: at each step it moves this share of the way to the factor at which the
    # layer keeps its budget on the batch. The same follow-the-batch rule as ``track_cut`` on the cut-off baseline.
    track: float | None = Field(None, gt=0, le=1)


class NeuronMaskSection(Strict):
    """The model's own MLP neurons, kept or zeroed per token; the model's weights stay frozen (but see ``train``)."""

    kind: Literal["neuron_mask"]
    mask: Annotated[ThresholdMask | TopKLayerMask | TopKPooledMask | HardConcreteMask | TopKGreedyMask | TopKScaledMask | BandMask,
                    Field(discriminator="kind")]
    calibration_batches: int  # training batches used for per-neuron scales and the initial thresholds
    # published baselines, 13 Dec: the calibration set as a number of contexts, the first of the training order, read
    # in batches of ``data.batch_contexts`` and one smaller last batch (500 contexts are 62 batches of 8 and one of
    # 4). ``calibration_batches`` is then not read. Absent, and so whole batches, in every run before.
    calibration_contexts: int | None = Field(None, ge=1)
    # What a dropped neuron is set to, and what magnitude is measured from: zero, or the neuron's
    # mean activation on the calibration batches. A GELU neuron that is "off" is not at zero.
    off_value: Literal["zero", "mean"] = "zero"
    # plan of 2026-11-17: a linear map from each MLP's input, added to its output and started at zero; and which
    # of the two is trained. Absent, and so no correction and the mask trained, in every run before.
    # "linear": y + x S + b, S and b from zero (the skip term alone). "recon_skip": y R + x S + b with R from the
    # identity, the form of Shabalin and Piotrowski (arXiv 2610.24521, appendix A.1), found by the source check of 17 Nov.
    # "recon" (one-run plan of 24 Nov, stage A2): y R + b alone, the re-mixing without the bypass from the MLP's input.
    # "recon_skip_rank1" (published baselines, 13 Dec): the third form of the same appendix, "recon+skip+rank1", in
    # our reading of it (the paper gives no formula): y R + x S + b + sum over the two signs s of (sum of p_s,i over
    # the neurons kept at the token whose activation has sign s) q_s, with p_s of size d_mlp and q_s of size
    # d_model. q starts at zero, so the form starts as "recon_skip" exactly; p starts uniform within
    # 1 / sqrt(d_mlp), because with both at zero neither would ever get a gradient.
    correction: Literal["linear", "recon_skip", "recon", "scale", "recon_skip_rank1"] | None = None  # scale: s y + b, one s a layer
    # improvement loop of 27 Nov: with ``run.init_from``, the start's trained correction is taken over as well as its
    # mask (a warm start from a finished baseline); absent, and so a correction from the identity, in every run before
    init_correction: bool = False
    # "both" (the joint test of 19 Nov): thresholds and correction trained together from the first step, the
    # correction at ``correction_lr`` (scaled by the run's schedule) and the thresholds at optim.lr.
    # "weights" (published baselines, 13 Dec; the distillation stage of the Goodfire report's fine-tuning): the mask
    # stays as it is and every weight of the model is trained under it. The run then holds a trained copy of the
    # model (the student, saved in its checkpoint); the model given to it stays frozen and is the teacher whose
    # next-token distribution the loss and every score are measured against.
    train: Literal["mask", "correction", "both", "weights"] = "mask"
    # with ``train: weights`` on a model too large for one card (14 Dec; Qwen3-8B's trained copy, its gradients and
    # Adam's two moments are about 160 GB): the trained copy's blocks are spread evenly over this many GPUs, the
    # embedding on the first and the unembedding on the last. Only where each layer sits changes: the arithmetic is
    # the single-card run's (checked on Qwen3-1.7B, one card against four).
    student_devices: int = Field(1, ge=1)
    # one-run plan of 24 Nov: per threshold, the distance travelled and the number of reversals of its update, kept
    # in the state (and so in every snapshot)
    instrument: bool = False
    # a candidate fix of the plan of 23 Nov (cause 5): each token's KL is capped, in the loss, at this quantile of
    # the batch's per-token KLs; the logged KL is the true one. None: no cap.
    kl_clip_quantile: float | None = Field(None, gt=0, le=1)
    correction_lr: float | None = None
    # large models, 8 Dec: each layer's gradient of the correction's stacked matrices is added straight into the
    # parameter's ``.grad`` (``mask._SliceGradient``) in place of autograd's route, which holds 11.7 GiB more at the
    # peak on Qwen3-14B. The same numbers.
    slice_gradients: bool = False
    # fixed-KL task of 3 Dec (step 4), the recipe of Shabalin and Piotrowski (arXiv 2610.24521, appendix A.1):
    # "fvu_plus_matched_kl" trains on the mean over layers of each layer's FVU (the corrected sparse MLP on the
    # unmodified model's MLP input, against that MLP's output) plus the KL, the KL multiplied at every step by
    # FVU / KL of that step (both detached), so that the two terms are equal in size. Absent: the KL alone.
    # layerwise comparison with transcoders, 12 Dec: "fvu" trains on reconstruction alone, each layer by itself. The
    # loss is the sum over ``layers`` of that layer's FVU (the mask applied to the unmodified model's activations,
    # the output projection and the correction on the unmodified MLP input, against that MLP's output). Thresholds
    # get the reconstruction's gradient through their estimators; the model is run only as far as the last of
    # ``layers`` and never with a mask in it. Counts are per layer (``active_l<layer>``), on unmodified activations.
    loss: Literal["kl", "fvu_plus_matched_kl", "fvu"] = "kl"
    # the layers a layerwise run trains and scores (every layer if not given); only with ``loss: fvu``
    layers: list[int] | None = None

    @model_validator(mode="after")
    def _correction_to_train(self):
        if self.train in ("correction", "both") and self.correction is None:
            raise ValueError(f"train: {self.train} needs a correction")
        if self.student_devices != 1 and self.train != "weights":
            raise ValueError("student_devices spreads the trained copy of a run with train: weights")
        if self.train == "weights" and (self.correction is not None or self.loss != "kl"):
            raise ValueError("train: weights trains the model's own weights on the KL; it takes no correction")
        if self.mask.kind == "band" and self.train not in ("mask", "correction"):
            raise ValueError("a band mask is not trained: it is scored as it is (train: mask, no steps) or under a trained correction")
        if self.mask.kind == "band" and self.calibration_contexts is None:
            raise ValueError("a band mask names its calibration set in contexts (calibration_contexts)")
        if self.correction_lr is not None and self.train != "both":
            raise ValueError("correction_lr is the correction's own rate when both are trained (train: both)")
        if self.loss != "kl" and self.correction is None:
            raise ValueError("a reconstruction loss needs a correction to train")
        if self.layers is not None and self.loss != "fvu":
            raise ValueError("layers names the layers of a layerwise run (loss: fvu); other losses mask every layer")
        if self.loss == "fvu" and self.mask.kind not in ("threshold", "topk_layer"):
            raise ValueError("a layerwise run (loss: fvu) takes a threshold or a per-layer top-k mask")
        if self.layers is not None and (not self.layers or len(set(self.layers)) != len(self.layers) or min(self.layers) < 0):
            raise ValueError(f"layers must be distinct layer indices: {self.layers}")
        return self


class FixedController(Strict):
    kind: Literal["fixed"]
    value: float


class RampController(Strict):
    kind: Literal["ramp"]
    value: float
    warmup_steps: int


class DualAscentController(Strict):
    kind: Literal["dual_ascent"]
    step_size: float
    cap: float | None
    ema_momentum: float
    initial: float


class PIController(Strict):
    kind: Literal["pi"]
    step_size: float
    proportional_gain: float
    initial: float
    signed: bool = False  # no floor at zero; added for T4, absent and so False in every run before it


ControllerSection = Annotated[
    FixedController | RampController | DualAscentController | PIController, Field(discriminator="kind")
]


class TargetWarmup(Strict):
    start: float  # the target at step 0
    steps: int  # steps over which it moves to the term's target
    # by a constant amount per step, or by a constant factor; added after the first T4 pilot
    shape: Literal["linear", "geometric"] = "linear"


class TermSection(Strict):
    count: str
    target: float
    sense: Literal["upper", "lower"]  # the target is a budget, or a floor
    penalty: Penalty
    controller: ControllerSection
    target_warmup: TargetWarmup | None = None  # added for T4; absent in every run before it
    # The controller follows this count instead of ``count``, and ``target`` and ``sense`` are then
    # about it. Added for the small-scale screen; absent in every run before it.
    driven_by: str | None = None

    @model_validator(mode="after")
    def _a_signed_multiplier_needs_a_two_sided_penalty(self):
        if getattr(self.controller, "signed", False) and self.penalty.kind != "relative":
            raise ValueError("a signed multiplier goes with the relative penalty: under a hinge a negative "
                             "multiplier would pay for exceeding the budget")
        return self


class ObjectiveSection(Strict):
    terms: list[TermSection]


class OptimSection(Strict):
    lr: float
    betas: tuple[float, float]
    eps: float
    # constant: optim.lr at every step, no warm-up (added 2026-11-14). two_phase (one-run plan of 24 Nov): warm-up
    # to optim.lr, held for the first third of the steps, then optim.lr_after to the end.
    schedule: Literal["cosine", "constant", "two_phase"]
    lr_after: float | None = None
    warmup_steps: int
    min_lr_factor: float
    max_grad_norm: float | None
    train_contexts: int
    repeat: bool = False  # read the train split again, in a fresh order, once it is used up (plan of 2026-11-17)
    # plan of 2026-11-20: batches whose gradients are summed into one step (1: one batch a step, as every run before)
    accumulate: int = Field(1, ge=1)
    # a candidate fix of the plan of 23 Nov (cause 1): each parameter's Adam step is multiplied by how consistently
    # its gradient points one way, |first moment| / sqrt(second moment), bias-corrected, in [0, 1]
    consistency_scaled: bool = False
    # fixed-KL task of 3 Dec: "muon" updates every parameter with two or more dimensions by Muon (each trailing
    # matrix on its own; ``lsae.training.muon``) and the rest by Adam, both at the scheduled rate. Absent: Adam.
    matrix_optimizer: Literal["adam", "muon"] = "adam"
    # large models, 8 Dec: Adam's fused step, which updates in place. The default step makes a temporary the size of
    # the trained parameters (8.4 GB for Qwen3-14B's correction), which does not fit beside the model on an 80 GB card.
    fused: bool = False
    # published baselines on the larger models, 14 Dec: how the gradient norm is clipped. "torch":
    # ``torch.nn.utils.clip_grad_norm_`` (every run before). "placement_free": the same clipping with the norm summed
    # in the parameters' order on one device (``training.loop.clip_gradients``), so that a model spread over several
    # cards is clipped by exactly the number it would be on one card. PyTorch's own sums card by card; the total
    # then differs in its last bits, and Adam turns that into different updates within a few steps (seen).
    clip: Literal["torch", "placement_free"] = "torch"


class ProbeSection(Strict):
    """The improvement loop's probe (``lsae.training.probe``): one fixed batch of held-out contexts every run
    measures itself on, written to ``metrics.parquet``."""

    rows: tuple[int, int]            # rows of the token file: held out, not test, the same for every run
    deep_points: int = Field(14, ge=2)   # about this many log-spaced steps get the per-layer reads
    reference: str | None = None     # a finished run (``starts/<name>``) whose final kept set this run's is compared with
    # validation KL at exactly K at the end: the common scale solved on the matched scoring's rows, these rows scored
    final_rows: tuple[int, int] | None = None
    # large models, 8 Dec: no copy of the correction is kept or made (the probe's own copies are 8.4 GB each on
    # Qwen3-14B). Left out: the correction's update-to-weight ratio and the half-batch gradient reads; the
    # correction's norms and singular values are read one layer at a time. Everything else is as without it.
    lean: bool = False


class LogSection(Strict):
    probe: ProbeSection | None = None  # plan of 2026-11-27; absent, and so off, in every run before
    every_steps: int
    checkpoint_every_steps: int | None
    # plan of 2026-11-17: fractions of the run's steps after which a neuron mask scores its validation rows
    validate_at: list[float] = []
    # plan of 2026-11-20: fractions of the run's steps after which the trainable's state is kept under snapshots/;
    # 0 keeps it as prepared, before the first step
    snapshot_at: list[float] = []


class MatchedSection(Strict):
    """A second evaluation at a realised L0 of ``target_l0``: the common scale of the gate's threshold(s) is
    solved on the first ``contexts`` rows of ``split``, then the usual evaluation is repeated with it."""

    target_l0: float
    split: Literal["val", "test"]
    contexts: int
    tolerance: float = 0.001


class EvalSection(Strict):
    split: Literal["val", "test"]
    contexts: int
    batch_contexts: int
    spliced_loss: bool
    matched: MatchedSection | None = None  # added for the plan of 2026-11-14; absent before


class RunConfig(Strict):
    run: RunSection
    model: ModelSection
    site: SiteSection | None  # where a dictionary reads and writes; null for a trainable that wraps the whole model
    data: DataSection | ToyDataSection
    trainable: Annotated[DictionarySection | NeuronMaskSection | CLTSection, Field(discriminator="kind")]
    objective: ObjectiveSection
    optim: OptimSection
    log: LogSection
    eval: EvalSection | None  # null for the toy model, whose evaluation has no settings

    @property
    def is_toy(self) -> bool:
        return isinstance(self.data, ToyDataSection)

    @model_validator(mode="after")
    def _the_toy_parts_go_together(self):
        toy_model = self.model.name == TOY_MODEL
        if not (self.is_toy == toy_model == (self.eval is None)):
            raise ValueError(f"toy data, the model {TOY_MODEL!r} and a null eval section go together")
        if self.is_toy and self.trainable.kind != "clt":
            raise ValueError("the toy model is only used with a transcoder (trainable kind clt)")
        return self

    @model_validator(mode="after")
    def _a_dictionary_needs_a_site(self):
        if (self.trainable.kind == "dictionary") != (self.site is not None):
            raise ValueError("site is required for a dictionary and must be null for any other trainable")
        return self

    @model_validator(mode="after")
    def _budgets_fit_the_splits(self):
        if self.is_toy:
            return self
        train_rows = self.data.train[1] - self.data.train[0]
        if self.data.train_more is not None:
            train_rows += self.data.train_more[1] - self.data.train_more[0]
        if self.optim.train_contexts > train_rows and not self.optim.repeat:
            raise ValueError(f"optim.train_contexts exceeds the train split ({train_rows} contexts)")
        eval_span = getattr(self.data, self.eval.split)
        if self.eval.contexts > eval_span[1] - eval_span[0]:
            raise ValueError(f"eval.contexts exceeds the {self.eval.split} split")
        if self.log.validate_at and self.trainable.kind != "neuron_mask":
            raise ValueError("log.validate_at scores a neuron mask; other trainables do not use it")
        if any(not 0 < f <= 1 for f in self.log.validate_at):
            raise ValueError("log.validate_at holds fractions of the run, in (0, 1]")
        if (self.optim.schedule == "two_phase") != (self.optim.lr_after is not None):
            raise ValueError("optim.lr_after is the two_phase schedule's second rate: give both or neither")
        if any(not 0 <= f <= 1 for f in self.log.snapshot_at):
            raise ValueError("log.snapshot_at holds fractions of the run, in [0, 1]")
        matched = self.eval.matched
        if matched is not None:
            if self.trainable.kind not in ("dictionary", "neuron_mask"):
                raise ValueError("eval.matched re-solves a dictionary's gate or a neuron mask's thresholds; other trainables have none")
            span = getattr(self.data, matched.split)
            if matched.contexts > span[1] - span[0]:
                raise ValueError(f"eval.matched.contexts exceeds the {matched.split} split")
        return self

    @property
    def n_steps(self) -> int:
        if self.is_toy:
            return self.data.steps
        return self.optim.train_contexts // (self.data.batch_contexts * self.optim.accumulate)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json")


def load_config(path: str | Path) -> RunConfig:
    with open(path) as handle:
        return RunConfig.model_validate(yaml.safe_load(handle))
