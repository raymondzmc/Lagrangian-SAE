# Draft: sections 2, 5 and 7

Draft of 17 Nov 2026 for the co-authors. These three sections rest on results already in hand, and they serve the
ICML paper and the ARR fallback alike. Numbers come from the reports named in brackets. Nothing here depends on
gates 1 to 4 of the plan of 2026-11-17, which are running.

## 2 Setup

**A budget as a constraint.** A sparse model keeps some units active per token: dictionary latents, transcoder
latents, or the model's own MLP neurons. We write the task loss as L(θ), the mean number of active units per token
as N(θ), and the budget as K. The problem is

  min over θ of L(θ) subject to N(θ) ≤ K.

A penalty method replaces the constraint by L + λN at a fixed λ, and the count it lands at depends on λ, the data
and the run. The Lagrangian method keeps the constraint and moves λ by dual ascent on the violation,
λ ← max(0, λ + η (N − K)/K), so that the count is K at the end of training whatever λ that takes.

**The multiplier is a price.** At a solution, the Karush-Kuhn-Tucker conditions say that every unit at its margin
(a token where it is only just kept or only just dropped) changes the loss by the same amount, λ, per unit of
count. One budget over many units therefore implies one price across them. That price is per unit of loss, and it
carries no promise about magnitudes. A rule that keeps the largest activations equalises magnitude at the margin,
and it solves the constrained problem only where magnitude is proportional to the loss a unit saves.

**When a projection exists.** For a dictionary trained jointly with its gate, the encoder can make magnitudes carry
the loss they save, and keeping the k largest per token (TopK), or the Kk largest per batch of k tokens
(BatchTopK), projects onto the constraint exactly on that batch. One threshold moved by dual ascent is the same
selection with memory: each step moves the threshold toward the batch's cut by a step proportional to the
violation. BatchTopK is the limit of a single batch and zero delay, where the step is large enough to land on the
cut at once. We expect the two to agree wherever the batch is large enough for its cut to be stable, and section 5
finds that they do.

**When none exists.** A frozen model's neurons were not trained to make magnitude equal to the KL a neuron saves
when kept. No top-k on magnitude is then a projection onto the constrained problem in loss units, and learned
thresholds under one multiplier can find a different and better solution. This is the case of section 3. The
spread of marginal prices under a top-k mask, measured in section 4, says how far top-k is from one price.

**Scoring at one count.** Every comparison is at the same realised count on held-out tokens. An arm with a free
common scale on its thresholds has it re-solved on validation rows so that the count is K within 0.1%, before the
test rows are scored once.

## 5 Controls: where a projection exists, the formulation loses nothing

**One threshold under dual ascent is BatchTopK.** On Pythia-70M at three batch sizes (8, 32 and 128 contexts a step)
and two budgets, on GPT-2 small layer 8 at four budgets (k = 16, 64, 128, 256), and on a twelve-layer cross-layer
transcoder at two total budgets (120 and 240), a single threshold moved by a normalised dual step reproduces
BatchTopK. Its explained variance (or fraction of variance unexplained) is within 0.0002 of BatchTopK's in all 13
cells, and its spliced loss is within the 5% margin. Its count as shipped, the mean of its threshold over the last
5% of steps, is within 0.9% of k in every run [2026-11-16 results, stages 2, 4 and 5].

The step size matters through its start, not its gain. A threshold that climbs from near zero cost loss at 128
contexts in the first screen. Starting from BatchTopK's cut for the first 10% of steps removed that loss, and the gain
and memory frozen after stage 2 then held across every later model and budget [stages 1 and 2].

**Per-latent thresholds are worth little where a projection exists.** JumpReLU dictionaries with one threshold per
latent under the same multiplier lead BatchTopK by 0.0005 to 0.0048 of explained variance. They pass the margin
only at k = 256 on GPT-2 small, on two seeds. A follow-up that tuned BatchTopK's dead-latent auxiliary loss
(window 0.5M tokens, coefficient 1/8) removed BatchTopK's dead latents at k = 16 and lifted its explained variance
by 0.012, above the untuned per-latent dictionary. At k = 256 the same tuning halved the dead share but gained only
0.0005, because the auxiliary loss reaches under 3% of the dead latents there [2026-11-17 dead-latent interim]. We
therefore report per-latent thresholds on dictionaries as a tie.

**The budget is hit in one run where a penalty misses.** A JumpReLU cross-layer transcoder under the published
quadratic target-L0 penalty ends 3% to 27% over its target, depending on coefficient and budget. The same transcoder
under one multiplier on its total L0 ends within 0.8% of the budget in all six runs [T4]. On the neuron basis, a
fixed coefficient equal to the multiplier's final value gives the same KL at the same sparsity, but held from the
first step it ends 21% to 36% under the budget [T3]. What the multiplier buys is the budget in one run, not a
better solution at a given count. Table 3 counts the runs a penalty needs to land within 1% of K.

**Cross-layer gates.** Cross-layer BatchTopK as published misses its budget at inference, by 9.2% and 5.2% at the
two budgets, because its per-latent thresholds are estimated after training. One threshold calibrated on held-out
batches after training, or quantile-matched per-latent thresholds, recover its training-time score within the
margins. The dual-ascent threshold needs no such step and is level with it [stage 5]. We do not claim that BatchTopK
cannot be deployed on cross-layer transcoders.

**Where freeing thresholds does not help.** Freeing per-latent thresholds under a KL fine-tune of a BatchTopK
dictionary, with the budget held by the common scale, gains 0.6% to 8.8% over the frozen controls, short of the 5%
margin in every seed at both budgets. The spread of prices per latent measured beforehand (1.8 to 2.4 between the
90th and 10th percentiles) had predicted that failure [stage 3b].

## 7 Related work and limits

**Prior art.** Thresholded neurons without training are CATS (Lee et al. 2024) and TEAL (Liu et al. 2024).
Non-uniform allocation across layers is studied by TEAL and WiSparse. Sparsity held by a multiplier on static gates
goes back to Gallego-Posada et al. (2022), and Edge Pruning (Bhaskar et al. 2024) uses it for circuits. DiffMask (De
Cao et al. 2020) learns input-dependent masks with a Lagrangian. Neurons as a sparse basis with a hand-set top-k
are Goodfire's "Neurons as an Interpretable Basis", Shabalin and Piotrowski (2026) and Arora et al. Each part of our
method exists. The contribution is their conjunction (input-dependent per-neuron thresholds on a frozen model,
trained against KL, under one budget across layers) and the size of its effect against training-free masks at
the same number of active neurons.

**What we do not claim.**
- A new constrained-optimisation method.
- Better dictionary reconstruction than BatchTopK at equal L0.
- That BatchTopK cannot be deployed on cross-layer transcoders.
- Any gain in inference speed; the efficiency literature works at 30% to 75% active and measures latency.
- That ours is the first Lagrangian mask for interpretability.

**Limits.**
- *Absolute damage.* On GPT-2 small the learned mask's KL is 0.63, 0.34 and 0.20 nats at 2%, 5% and 10% of neurons
  active [T3]. That is far from a replacement model. The claim is relative to masks at the same count.
- *Model sizes.* The results are on models of 124M to 1.5B parameters, while the published neuron-basis results are
  at 4B to 35B parameters, where top-k is reported to cost a few percent of loss.
- *Off value.* A dropped neuron takes its mean activation, not zero; zeroing costs 2.5 to 3.5 nats on GPT-2 in every
  arm [T3].
- *Corrections.* Methods that train a correction to the model (Shabalin and Piotrowski) are a different class: they
  change what the model computes. We report them beside the masks and run them for fewer tokens than their authors.
- *Interpretability.* Sparser is not shown to be more interpretable. Section 6 measures task faithfulness against
  size and nothing else.
