# Learned thresholds under one budget for a sparse neuron basis

Full draft of 18 Nov 2026 for the co-authors, written for ICML 2027 (the lead author's route of 18 Nov). It replaces
`draft-sections-2-5-7.md`. Every number comes from a report under `reports/`, named in brackets; figures are made by
`python scripts/figures.py`. Gemma-2-2B and the final three-seed runs wait for the co-author cluster; where they will
go is marked **[cluster]**.

## Abstract

Interpretability work increasingly reads a language model through its own MLP neurons, keeping a few percent of
them active per token with a hand-set top-k in every layer. We treat that sparsity as a constraint: one budget on the
number of active neurons across all layers, held by a Lagrange multiplier, with one learned threshold per neuron
trained against the KL divergence from the unmodified model. At 2% to 10% of neurons active, on GPT-2 small,
Qwen2.5-0.5B and Qwen2.5-1.5B, the learned mask leaves 36% to 81% less KL than the best of eight training-free masks,
including per-layer thresholds, greedy allocation across layers and re-allocated top-k, in every seed. The gain needs
per-neuron, input-dependent thresholds; it does not come from sharing the budget across layers. Trained on a task, the
mask gives a clean faithfulness curve on IOI, and the same training gains nothing on a re-initialised model. Two
limits are stated plainly: on the gated Qwen models, from 30% of neurons active, a single threshold per layer is
better; and a trained linear correction to the masked model, which changes what the model computes, beats every mask.
Where a projection onto the budget exists, as for sparse autoencoders, dual ascent on one threshold reproduces
BatchTopK to within 0.0002 of explained variance, so the formulation costs nothing there.

## 1 Introduction

A sparse basis is only as useful as what it leaves of the model. Sparse autoencoders and transcoders build a new
basis and pay for it in reconstruction error; a growing line of work instead keeps the model's own MLP neurons and
switches most of them off per token (Goodfire 2026; Shabalin and Piotrowski 2026; Arora et al.). Every one of these
sets the sparsity by hand: the same top-k in every layer, chosen once.

We argue that the number of active neurons is a budget, and that a budget is a constraint with one price. Holding
it by dual ascent gives the price, a multiplier on the count, and lets learned thresholds put the neurons where they
cost the model least. Where a projection onto the constraint exists, as BatchTopK is for a dictionary trained with
its gate, this changes nothing, and we show it changes nothing (section 5). On a frozen model's neurons no
projection is the solution, because nothing trained the neurons' magnitudes to equal what they contribute to the
output, and the learned thresholds find a much better one (Figure 1).

Contributions:

1. Learned per-neuron thresholds on a frozen model, under one budget across layers and trained against KL, preserve
   far more of the model than any training-free mask at the same count, at 2% to 10% of neurons active, on three
   models (section 3).
2. Ablations that locate the gain: per-neuron and input-dependent thresholds are needed; the shared budget and the
   off value are not the source (section 4).
3. Controls: where a projection exists the formulation reproduces BatchTopK, and a multiplier lands on budget in one
   run where a penalty needs a sweep (section 5).
4. A downstream use: trained on a task, the mask is a faithful circuit at a few percent of neurons, and not on a
   re-initialised model (section 6).

![Figure 1](figures/fig1-kl-vs-share.png)

*Figure 1. KL from the unmodified model against the share of MLP neurons active, at a matched count, mean of three
seeds. The dashed line is top-k with a trained correction, which changes the model.*

## 2 Setup

**The problem.** A frozen model's MLP neuron i in layer l has activation a_i on each token. A mask keeps it or replaces
it with its mean b_i (zeroing costs 2.5 to 3.5 nats on GPT-2 small in every method [T3]). The count N is the mean number
kept per token over all layers, the budget K, and the loss the KL divergence from the unmodified model's next-token
distribution. We solve min KL subject to N ≤ K.

**Learned thresholds.** Neuron i is kept when |a_i − b_i| / s_i > θ_i, with s_i its mean magnitude. The thresholds
are trained with the straight-through estimators of JumpReLU (Rajamanoharan et al. 2024), started at per-neuron
percentiles of the budget. One proportional-integral multiplier on N holds the budget: the loss is KL + λ(N − K)⁺,
and λ moves with the relative violation. The thresholds' learning rate is part of the method: each cell (model and
budget) is trained at 0.1 and at 0.01, and the rate with the lower KL at K on validation rows is kept, so the method
costs twice one training run. No single rate serves every cell: 0.1 is 3% to 9% better at 5% of neurons on the Qwen
models, and at 30% and 50% it lets the thresholds wander on gradient noise (appendix, the drift diagnosis), where
0.01 lowers KL 1.7 to 3.2 times. **[pending: the rate-0.01 runs on GPT-2 small and at 2% and 10% on Qwen2.5-0.5B;
until then those cells are at rate 0.1 without the choice]**

**The multiplier is a price.** At a solution every neuron at its margin saves the same KL per unit of count, λ. A rule
that keeps the largest magnitudes equalises magnitude at the margin instead, and solves the problem only where
magnitude is proportional to the KL a neuron saves.

**When a projection exists.** For a dictionary trained jointly with its gate, the encoder can make magnitude carry the
loss, and BatchTopK projects onto the constraint exactly on each batch. One threshold moved by dual ascent is the same
selection with memory; BatchTopK is its limit of one batch and zero delay.

**Scoring.** Every method is scored at the same count on held-out tokens: a threshold method's common scale is solved
on validation rows to keep K within 0.1%, then the test rows are scored once. A lead is at least 30% less KL in every
seed; under 15% on average is a fail. These rules were fixed before any run [plan of 2026-11-17].

## 3 The neuron basis

**Baselines.** Eight training-free masks, each given a small grid chosen on validation data: uniform per-layer top-k
(the literature's method); pooled top-k over layers; both ranked by magnitude times output-weight norm; per-neuron
percentile thresholds; one threshold per layer (the CATS and TEAL analogue); re-allocated top-k with the learned
mask's own per-layer counts; and greedy allocation across layers on the KL (ours, after TEAL's greedy idea). As
references, attribution top-k (activation times the loss gradient), random and inverse selection. Each published
baseline was checked against its source before its first run [reports/data/2026-11-baseline-sources.md].

**Result.** On GPT-2 small the learned mask leads the best training-free mask at all five budgets, by 70%, 79%, 80%,
69% and 50% at 2%, 5%, 10%, 30% and 50% active, in every seed [gates 1 and 2]. On Qwen2.5-0.5B it leads at 2%, 5% and
10% (60%, 53%, 36%) and loses at 30% and 50% to one threshold per layer [gates 1 and 2]. On Qwen2.5-1.5B it leads at 5%
by 57% and loses at 30% [gate 3]. The learned mask falls under 0.1 nats at 18.5% of neurons on GPT-2 small, where
uniform top-k needs 39.8%. **[cluster]** Gemma-2-2B, with the public Gemma Scope transcoders at a matched number of
active units.

**Table 1** (from `python scripts/tables.py neurons`): KL at a matched count, three seeds, every method, every model
and budget.

**A stronger class.** A trained linear correction to the masked model (Shabalin and Piotrowski 2026: an
identity-started map on the masked MLP output, plus a skip from the MLP input) on plain uniform top-k halves the
learned mask's KL at 5% on all three models (0.17 against 0.32 on GPT-2 small; 0.43 against 0.88 on Qwen2.5-0.5B;
0.38 against 0.71 on Qwen2.5-1.5B, one seed). Whether learned thresholds help under a correction is open: our run of
the combination let the count drift off budget. The correction changes what the model
computes, and we put it beside the masks, not among them.

## 4 What produces the gain

![Figure 3](figures/fig3-ablations.png)

*Figure 3. The learned mask's KL reduction over each ablation on GPT-2 small, mean of three seeds.*

- **Per-neuron thresholds are needed.** One learned threshold per layer has 78% to 79% more KL on GPT-2 small and
  32% to 49% more on Qwen2.5-0.5B.
- **Input dependence is needed.** A static mask, one hard-concrete gate per neuron trained under the same multiplier
  (Louizos et al. 2018, started open as Edge Pruning does), is 95% to 96% behind on GPT-2 small and 88% to 93% on
  Qwen2.5-0.5B (it does not reach its budget in training; inference keeps exactly K).
- **The shared budget is not the source.** One multiplier per layer at K/L each comes within 1% to 2% on both models.
- **Nor the off value.** With dropped neurons at zero instead of their mean, the lead over top-k under the same off
  value is 88% to 92% on GPT-2 small and 47% to 63% on Qwen2.5-0.5B.
- **Prices.** We measured the KL each neuron saves at its margin. Under learned thresholds the spread of prices
  narrows by 25.7 times on GPT-2 small, but only 1.5 and 1.3 times on the two Qwen models, where the gain is also
  smaller. Neither the first-order estimate nor exact toggling shows the prices equalised, and the two disagree in
  rank, so we report the spreads and make no claim about one price [gates 1 and 2; final matrix].
- **Seeds agree.** The learned thresholds of different seeds correlate at 0.85 to 0.87 (Spearman, all neurons).

## 5 Controls: where a projection exists, the formulation loses nothing

**One threshold under dual ascent is BatchTopK.** On Pythia-70M at three batch sizes and two budgets, on GPT-2 small
layer 8 at four budgets, and on a twelve-layer cross-layer transcoder at two total budgets, one threshold moved by a
normalised dual step reproduces BatchTopK to within 0.0002 of explained variance in all 13 cells, with its count as
shipped within 0.9% of k [2026-11-16 results]. Per-latent thresholds on dictionaries are a tie once BatchTopK's
dead-latent loss is tuned [2026-11-17 dead-latent interim].

**The budget in one run.** A cross-layer transcoder under the published quadratic target-L0 penalty ends 3% to 27%
over target; under one multiplier, within 0.8% in all six runs [T4]. On the neuron basis a fixed coefficient reaches
the multiplier's KL at the same count, but a five-value sweep around the multiplier's own value lands 17% to 73% off
the budget (Table 3).

**Cross-layer gates.** The per-latent thresholds published for cross-layer BatchTopK miss the budget at inference by
9.2% and 5.2%; one threshold calibrated after training recovers the training-time score [stage 5].

## 6 Downstream: a faithful circuit at a few percent of neurons

![Figure 5](figures/fig5-faithfulness.png)

*Figure 5. Faithfulness on MIB's IOI test split against the share of MLP neurons kept, GPT-2 small, mean of three
seeds. Not on MIB's leaderboard axis (see text).*

We train thresholds on IOI's train split against the KL of the answer position, with dropped neurons at their value on
MIB's counterfactual prompt, and score with MIB's faithfulness metric (Mueller et al. 2025): (m(circuit) − m(empty)) /
(m(full) − m(empty)), m the logit difference of the indirect object over the subject. The mask is 74% faithful at 2% of
neurons and 90% at 5%, rising monotonically to 96% at 50%; keeping every neuron gives 100%. The task-agnostic mask of
section 3 is 48% to 87%, uniform top-k 25% to 88%. On a re-initialised GPT-2 small the same training gains nothing over
top-k (−1.6% on the answer's KL, against +89% on the trained model), so the mask is not building a mechanism of its own
[gate 4 pilot].

MIB's circuits are sets of edges between attention heads and MLP submodules, sized by a weighted edge count; ours are
MLP neurons kept per token. The curves are therefore not on MIB's leaderboard axis, and we do not compare with its
methods' numbers.

## 7 Related work and limits

**Prior art.** Thresholded neurons without training: CATS (Lee et al. 2024), TEAL (Liu et al. 2024). Allocation across
layers: TEAL, WiSparse. Sparsity held by a multiplier on static gates: Gallego-Posada et al. (2022); for circuits,
Edge Pruning (Bhaskar et al. 2024). Input-dependent masks with a Lagrangian: DiffMask (De Cao et al. 2020). Neurons
as a sparse basis with a hand-set top-k: Goodfire (2026), Shabalin and Piotrowski (2026), Arora et al. The novelty is
the conjunction and its measured effect, not any one part.

**What we do not claim.** A new constrained-optimisation method; better dictionary reconstruction than BatchTopK; that
BatchTopK cannot be deployed on cross-layer transcoders; any inference-speed gain; the first Lagrangian mask for
interpretability; that the masks are more interpretable than other bases.

**Limits.**
- *High shares on gated models.* **[pending the last three seeds; reports/2026-11-21-drift-diagnosis.md]** At rate
  0.1 the learned mask loses from 30% on Qwen2.5-0.5B and 1.5B to one threshold per layer; the cause is noise in
  the per-neuron gradient (a Qwen step gives each neuron about 14 times fewer tokens of signal than a GPT-2 step).
  With the rate chosen on validation it is ahead there, by 13% to 25%, under the 30% we call a lead.
- *Corrections.* A trained correction on top-k beats the learned mask; our correction runs are shorter than their
  authors' (20M tokens against about 164M).
- *Absolute damage.* At 5% of neurons the learned mask's KL is 0.32 nats on GPT-2 small and 0.71 to 0.88 on the Qwen
  models: far from a replacement model.
- *Scale.* Up to 1.5B parameters; the neuron-basis literature works at 4B to 35B. **[cluster]**
- *Downstream.* One task, one model, on our own size axis.

## Appendix

The full tables (every method at every budget on three models, the ablations on two, the price reads, the IOI pilot)
are in `appendix.md`, generated by `bash scripts/make_appendix.sh`. Still to add from the reports: the batch-size
sweep; dead latents and what the auxiliary loss reaches; the negatives (T5; the free gate under KL); cost per method;
the convergence rule and the doubled cells. Impact and compute statements: `statements.md`. Code: an anonymised
archive made by `bash scripts/make_anonymous_archive.sh <out.zip> <identifying words>`.
