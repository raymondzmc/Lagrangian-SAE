# ICML 2027 submission plan: a sparsity budget for the neuron basis

Nov 17, 2026 · @Raymond

## Summary

The plan tests one claim through five gates by Fri 18 Dec 2026, then either writes the ICML paper in five weeks or moves to a fallback venue.

- **Claim under test:** per-neuron thresholds on a frozen model, trained against KL to the unmodified model under one global budget, preserve more of the model than any training-free mask at the same number of active neurons.
- **Paper shape:** the neuron basis is the lead result. The SAE and transcoder legs become controls, where dual ascent reproduces BatchTopK.
- **Deadlines:** abstract 14 Jan 2027, paper 22 Jan 2027, both AoE.
- **Money:** gate caps total $145 of about $190 left on vast.ai. Final three-seed runs go to the co-author cluster.
- **Odds (my judgment, not a calculation):** 5% to 10% for an ICML acceptance from today, 30% to 40% if every gate passes. Gate 3 (scale) moves the number most.
- **Not yet seen:** the final report of the dead-latent check (wave 2 was due about 08:00 UTC on 17 Nov) and any T3 result after 12 Nov. Gate 0 reads both.

## The paper

The paper argues that a sparsity budget is a constraint with one price, and that pricing it by dual ascent matters exactly where no projection can enforce it: the model's own neurons.

**Working title (suggestion):** A sparsity budget for the neuron basis: learned thresholds under one price.

### Contributions, in the order the paper states them

| # | Contribution | Evidence | Status |
| --- | --- | --- | --- |
| 1 | Learned per-neuron thresholds on a frozen model, under one cross-layer budget priced in KL, beat training-free masks at equal active neurons | Gates 1 and 3 | T3 pilot: KL 74% to 86% below per-layer top-k on GPT-2 small; strong baselines and scale pending |
| 2 | A diagnostic: the spread of marginal prices under an existing method predicts how much a learned budget can gain | Gate 2 price read | Measured on SAE latents (spread 1.8 to 2.4, and a tie as predicted); neurons pending |
| 3 | Controls: where a projection exists, dual ascent on one threshold is BatchTopK, and a multiplier lands on budget where a penalty misses | SAE stages 2 to 5; T4 | Established: within 0.0002 of explained variance in 13 cells; penalty 3% to 27% over target, multiplier within 0.4% |
| 4 | The sparse neuron basis is usable downstream | Gate 4 | Not started |

### What the paper does not claim

- A new constrained-optimisation method. Gallego-Posada et al. (2022) own the constraint with dual ascent on static gates.
- Better SAE reconstruction than BatchTopK at equal L0, unless the dead-latent check ends in the warm start's favour.
- That BatchTopK cannot be deployed on cross-layer transcoders. One calibrated threshold fixes the published miss.
- Any inference-efficiency claim. The efficiency literature works at 30% to 75% active with measured latency.
- "First Lagrangian mask for interpretability". DiffMask (2020) and Edge Pruning use multipliers.

### Prior art to concede in one paragraph

Thresholded neurons without training (CATS, TEAL); non-uniform layer allocation (TEAL, WiSparse); multiplier-enforced sparsity on static gates (Gallego-Posada et al., Edge Pruning); input-dependent masks with a Lagrangian (DiffMask); neurons as a sparse basis with hand-set top-k (Goodfire, Shabalin and Piotrowski, Arora et al.). The novelty is the conjunction and the measured effect, not any single part.

### Section outline

ICML 2026 allowed 8 pages of main text; the 2027 call is not posted, so the split below assumes 8.

| Section | Content | Pages | Fed by |
| --- | --- | --- | --- |
| 1 Introduction | The budget as a constraint; the one-price argument; the headline figure | 1.0 | Gate 1 |
| 2 Setup | Constraint, multiplier, marginal price; when a projection exists | 1.0 | Existing derivation |
| 3 The neuron basis | Method, baselines, main result on three models | 2.0 | Gates 1 and 3 |
| 4 What produces the gain | Ablation grid; price read; learned allocation across layers | 1.25 | Gate 2 |
| 5 Controls | Equivalence with BatchTopK on SAEs and a cross-layer transcoder; budget attainment | 1.0 | SAE stages, T4 |
| 6 Downstream | Faithfulness against size; re-initialised-model control | 1.0 | Gate 4 |
| 7 Related work and limits | The concession paragraph; absolute KL; model sizes | 0.75 | Notes in hand |

## Calendar

&#91;embedded content: plan timeline · four gates, one decision, two deadlines\]

The gates overlap so that the scale test starts before the baseline result is read; a failure at gate 1 on 25 Nov stops the later gates the same day.

### ICML 2027 rules that bind the calendar

| Rule | Detail | Source |
| --- | --- | --- |
| Deadlines | Abstract registration 14 Jan 2027; full paper 22 Jan 2027 | [ICML 2027 quotas page](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas) |
| Reciprocal reviewer | Named at abstract registration; needs an accepted paper at a listed venue (ICML, NeurIPS, ICLR, ACL and others) by 14 Jan; workshop and short papers do not count | same page |
| Reviewing window | 24 Feb to 16 Mar 2027; a missed or very poor review can get the paper desk rejected | same page |
| Quotas | At most 20 submissions per author; one reviewer covers at most 6 submissions; authors on 3 or more papers must serve on the programme committee | same page |
| Profiles | Eligibility is read from OpenReview profiles; wrong profile information can lead to desk rejection | same page |
| Length | 8 pages of main text in 2026, over-length papers rejected automatically; references and appendices unlimited, in the same PDF | [ICML 2026 author instructions](https://icml.cc/Conferences/2026/AuthorInstructions) |
| Anonymity | No links to public repositories; code goes in an anonymised archive | same page |

The 2027 call for papers was not posted on 17 Nov, so the last two rows are last year's rules and need a check when it appears.

## Rules fixed before any run

These rules are committed with the plan file, before the first config is written.

- **Budget unit:** the share of MLP neurons active per token, averaged over layers and tokens.
- **Scoring:** every arm is scored at the same realised share, within 1%, on held-out tokens. The learned arm's common scale is re-solved on validation rows, as in the SAE stages.
- **A lead:** KL at least 30% below the best competing arm, in every seed. Under 15% is a fail. Between the two is unresolved.
- **Baseline fairness:** each baseline's free settings get a small grid, fixed here, and are chosen on validation rows. The learned arm keeps T3's settings. The dead-latent check showed what an untuned baseline costs.
- **One round per gate:** no second grid after a result is seen.
- **Kept from every run:** the final checkpoint and the per-step logs. Two earlier rounds lost reads because checkpoints were gone.
- **Reporting:** every arm that ran is reported, including the ones that fail. Tables are generated by `scripts/tables.py`, never typed.
- **Deviations:** any change after the plan is committed is listed in the report as decided with or without the lead author.

## Experiment settings

The learned arm keeps T3's training settings. Everything else here is a proposal, because T3's configs were not visible when this was written; where T3 already fixes a value, T3 wins.

### Common to every arm

- **Data:** the pinned OpenWebText files, 128-token contexts, split into train, validation (selection and re-solving the scale) and test (reported numbers only).
- **Seeds:** 42, 0, 1.
- **Metrics:** KL to the unmodified model and loss increase per token; realised active share overall, per layer and per token; neurons never active on 10M held-out tokens; GPU-hours per arm.
- **Position 0:** excluded from the KL and from the count. It distorted the old SAE pipeline.

### Models

| Model | MLP neurons | Contexts a step | Test tokens | Where |
| --- | --- | --- | --- | --- |
| GPT-2 small | 12 x 3,072 = 36,864 | 64 | 1M | vast.ai |
| Qwen2.5-0.5B | 24 x 4,864 = 116,736 | 32 | 1M | vast.ai |
| Qwen2.5-1.5B | 28 x 8,960 = 250,880 | 16 | 0.5M | vast.ai |
| Gemma-2-2B | to confirm at set-up | to confirm | 0.5M | co-author cluster (gated model) |

- **Optimiser steps, not tokens, are held equal across models.** The batch-size sweep showed step count moves results far more than batch size.
- The batch sizes for the Qwen models are guesses for a 24 GB card. Gate 0's timing pilot settles them.

### Budgets

2%, 5%, 10%, 30% and 50% of neurons active on the two small models; 5% and 30% on the larger ones. The low end is the interpretability regime. The high end is where the efficiency literature has published numbers.

### Learned thresholds

- **Start at budget:** each threshold begins at its layer's percentile for the target share, so the run starts as the percentile baseline. A cold start is what cost the old global-threshold arm at 128 contexts.
- **Multiplier:** T3's step if it held the budget. Otherwise the normalised step frozen after SAE stage 2: gain 0.2, memory 0.99, clamp 0.5 to 50.
- **What ships:** the geometric mean of each threshold over the last 5% of steps.
- **Convergence rule:** validation KL flat to within 1% over the last 10% of steps. If not, double the steps once.

### Baselines and ablation arms

| Arm | Setting | Grid |
| --- | --- | --- |
| Per-layer top-k, pooled top-k | T3's definitions | none |
| Percentile thresholds (CATS style) | Calibrated on 1M clean tokens; common scale re-solved on the masked model | none |
| Greedy layer allocation (TEAL style) | Start uniform; repeatedly move part of a layer's share to wherever it costs least KL; 0.25M calibration tokens | move 5% or 10% of a layer's share |
| Write-size ranking | T3's control: activation times output-weight norm | none |
| Gradient-attribution reference | Per token, rank by activation times gradient of the next-token loss; pooled top-k. An upper reference, not a baseline | none |
| Random, inverse | Per token, at the same share | none |
| Top-k plus linear correction | The Shabalin and Piotrowski recipe, same steps as the learned arm. Labelled as modifying the model | two learning rates |
| Static hard-concrete mask | Stretch (-0.1, 1.1), temperature 2/3, same multiplier rule and steps | two learning rates |
| Fixed coefficient | The multiplier's final value times 0.25, 0.5, 1, 2, 4 | as listed |
| One threshold per layer | Same training, one learned parameter per layer | none |
| One multiplier per layer | Equal per-layer budgets, same training | none |

The attribution reference uses the next-token loss because the gradient of KL is zero at the unmasked model.

## Gate 0: reads (17 to 18 Nov, cap $5)

Gate 0 costs almost nothing and decides how much of gates 1 and 2 already exists.

- [ ] Read T3's fixed-coefficient sweep, re-allocated top-k and Qwen2.5-0.5B repeat, all launched on 12 Nov.
- [ ] List which T3 checkpoints and per-step logs survive.
- [ ] Record T3's gate definition on gated MLPs, its steps, learning rate, kernel width and cost per run.
- [ ] Confirm whether position 0 is excluded from the KL and the count.
- [ ] Read the final report of the dead-latent check and close or keep the warm-start section.
- [ ] Timing pilot: a tenth of one threshold run on Qwen2.5-1.5B, for seconds per step and memory.
- [ ] Replace every cost estimate in this plan with a figure from those logs.

**Stops the plan here:** T3's re-allocated top-k already comes within 15% of the learned mask, or the Qwen2.5-0.5B repeat shows no gain. A fixed coefficient that matches the multiplier does not stop the plan; it changes the framing (gate 2).

## Gate 1: does the gain survive strong baselines? (18 to 25 Nov, cap $30)

Gate 1 asks whether learned thresholds still win once the baselines allocate the budget across layers without training.

**Setup:** GPT-2 small and Qwen2.5-0.5B, three seeds, five budgets.

| Arm | Trains? | Runs needed | Status |
| --- | --- | --- | --- |
| Learned thresholds | yes | 30 (2 models x 5 budgets x 3 seeds) | 9 exist on GPT-2 at 2%, 5%, 10%; the Qwen repeat may cover more |
| Per-layer top-k, pooled top-k, percentile, write-size ranking | no | scoring only | Done on GPT-2 at three budgets; repeat on Qwen and at 30%, 50% |
| Greedy layer allocation | no | calibration and scoring | New |
| Gradient-attribution reference | no | scoring only | New |
| Random and inverse selection | no | scoring only | New |
| Top-k plus linear correction | yes | 16 (2 models x 5% and 30% x a 2-rate pilot, then 2 more seeds) | New |
| Learned thresholds plus the same correction | yes | 12 (2 models x 2 budgets x 3 seeds) | New |

**Pass:** a lead over the best training-free arm at three or more of the five budgets, on both models.

**Fail:** the best training-free arm comes within 15% at three or more budgets on either model.

**Also reported, no rule attached:**

- The budget at which KL falls under 0.1 nats. Reviewers judge absolute damage as well as the gap.
- How close the learned arm comes to the gradient-attribution reference.
- The linear-correction arms, as a comparison with methods that change the model.

**Feeds the paper:** the headline figure (KL against active share, all arms) and the main table of section 3.

## Gate 2: what produces the gain? (18 to 25 Nov, cap $15)

Gate 2 separates the four things the method changes at once: learned thresholds, one per neuron, input-dependent, under one global multiplier.

**Setup:** GPT-2 small at 5% and 10% active, three seeds. Runs share machines with gate 1.

| Ablation | Question it answers | Runs | Reading |
| --- | --- | --- | --- |
| Fixed coefficient at the multiplier's final value | Does the multiplier do more than find a coefficient? | 6 | If equal: the multiplier's value is budget attainment in one run |
| Fixed-coefficient sweep, five values | How many runs does a penalty need to land within 1% of budget? | 10 (may exist from T3) | Feeds the run-count table |
| One threshold per layer | Is per-neuron resolution needed? | 6 | **Stops the direction if within 15% of the full method:** it is learned CATS |
| One multiplier per layer, equal budgets | Does the cross-layer budget matter? | 6 | If equal: allocation across layers is not the source |
| Static hard-concrete mask | Does input dependence matter? | 8 (2-rate pilot, then 3 seeds) | **Stops the direction if within 15%:** it is existing circuit pruning |
| Mean replacement in place of zero | Is the gain tied to zero ablation? | 6 | Framing, and the bridge to gate 4 |

**The price read on neurons.** On 1M held-out tokens, estimate each neuron's marginal KL per active token, under per-layer top-k and under learned thresholds. Use the estimator from SAE stage 1 and check it by exact ablation on 200 neurons.

- **Prediction, fixed now:** the 90th-over-10th percentile spread is 10 or more under top-k and under 3 under learned thresholds.
- **If the prediction holds:** contribution 2 stands, and one figure explains both the SAE tie and the neuron gain.
- **If the spread under top-k is already under 3:** the one-price argument does not explain the gain, and contribution 2 is cut.

**Also logged:** the learned allocation across layers, and the rank agreement of thresholds across seeds.

**Feeds the paper:** section 4 (the ablation figure, the price figure, the allocation figure) and the run-count table.

## Gate 3: does it hold at scale? (23 Nov to 4 Dec, cap $70)

Gate 3 is the largest single risk: on large gated-MLP models plain top-k already costs little, so the headroom for learned thresholds may shrink.

**Reference point:** Goodfire reports a 2.9% rise in loss (KL 0.14 nats) from training-free top-k on a 35B mixture-of-experts model. That model's router has already removed most neurons, so it is not a like-for-like baseline for a dense model.

**Main run, on rented machines**

- **Model:** Qwen2.5-1.5B (not gated on Hugging Face, same family as the 0.5B model).
- **Budgets and seeds:** 5% and 30% active, two seeds.
- **Arms:** learned thresholds (4 runs) against the two best training-free arms from gate 1, plus top-k with the linear correction on one seed (2 runs).
- **Pass:** the gate 1 rule at both budgets.
- **Fail:** the best training-free arm comes within 15% at both budgets.
- **Shrink rule:** if the timing pilot puts one run above 6 GPU-hours, keep only the 5% budget.

**Second run, in the buffer week (11 to 18 Dec), on the co-author cluster**

- **Model:** Gemma-2-2B. It has public transcoders (Gemma Scope) and is in the MIB model set.
- **Comparison:** learned thresholds against public transcoders on KL at a matched number of active units, as Shabalin and Piotrowski do.
- **Role:** this is the comparison reviewers in this line will look for. It is not part of the gate's pass rule, because cluster access is not confirmed.

**Feeds the paper:** the third and fourth model columns of the main table, and the transcoder comparison.

## Gate 4: is the sparse basis useful? (25 Nov to 11 Dec, cap $25)

Gate 4 is the least defined gate, so it opens with a three-day pilot whose only job is to decide what the downstream section measures.

**Why this target:** the accepted evaluation for neuron-basis work is behavioural, meaning how much task faithfulness survives at a given number of active neurons. MIB's faithfulness-against-size curves are the standard instrument, and the method returns a mask at each stated size in one run.

### Pilot (25 to 28 Nov): GPT-2 small on IOI

Can a threshold mask be scored on MIB's curve, with off neurons taking the counterfactual run's value instead of zero?

- **Yes, if:** the curve is monotone in the budget and the full-budget point reproduces the unmasked model.
- **Read on 28 Nov.** The lead author confirms the target before the full runs start.

### If the pilot says yes (28 Nov to 11 Dec)

- **Tasks and models:** IOI, arithmetic and MCQA on GPT-2 small and Qwen2.5-0.5B, using MIB's released splits, circuit sizes and scoring code unchanged.
- **Baselines:** EAP-IG, Edge Pruning, attribution top-k and uniform per-layer top-k.
- **Pass:** level with the best baseline, or ahead, on two of three tasks on both models.

### If the pilot says no

- **Fallback measure:** task accuracy under the task-agnostic mask at a fixed active share, against the gate 1 baselines.
- **Honest label:** this is close to gate 1 with a different metric. The paper says so, and the ICML odds drop to the "modest downstream" row of the decision table.

### Controls, run either way

| Control | Objection it answers | Pass |
| --- | --- | --- |
| Same procedure on a re-initialised GPT-2 small | A learned mask can construct a mechanism the model does not use | The gain over top-k is gone or much smaller |
| Rank agreement of thresholds across seeds | The solution is arbitrary | Agreement reported; low agreement is a stated limit |
| Agreement with the gradient-attribution ranking | Kept neurons are not the ones the model relies on | Reported per layer |

**Not used as evidence:** automated-interpretability scores, SCR, TPP, steering, or any latency number. The 2026 audits make each of these a liability.

**Feeds the paper:** section 6.

## Decision on 18 Dec, and the final runs

The go or no-go is read from the gates, by the rules above, on Fri 18 Dec.

| Result | Route |
| --- | --- |
| Gates 1, 3 and 4 pass; gate 2 does not stop it | **ICML 2027**, neuron-led, SAE and transcoder legs as controls |
| Gates 1 to 3 pass; gate 4 is the fallback measure or a draw | Lead author's call: ICML at roughly half the odds, or NeurIPS 2027 |
| Gate 1 passes; gate 3 fails | Small-model finding plus the equivalence result: ARR January (4 Jan) or a workshop |
| Gate 1 fails, or gate 2 stops the direction | Drop the neuron leg; ARR January with the control paper |

**Early stop:** if gate 1 fails on 25 Nov, gates 3 and 4 stop spending the same day.

### If the route is ICML: 18 Dec to 22 Jan

**Final run matrix (co-author cluster, three seeds throughout)**

| Block | Models | Budgets | Arms |
| --- | --- | --- | --- |
| Main result | GPT-2 small, Qwen2.5-0.5B, Qwen2.5-1.5B, Gemma-2-2B | Five on the small models, 5% and 30% on the larger | Learned thresholds, every gate 1 baseline |
| Ablations | GPT-2 small, Qwen2.5-0.5B | 5%, 10% | The gate 2 grid, repeated on the second model |
| Price read | All four models | 5% | Top-k and learned |
| Downstream | GPT-2 small, Qwen2.5-0.5B, Gemma-2-2B (the MIB set) | MIB's sizes | Learned thresholds, MIB baselines, the controls |
| Controls | No new runs | n/a | SAE stages 2 to 5 and T4, as they stand |

**Milestones**

- [ ] 18 Dec: code frozen at one commit; every headline number is re-run from it.
- [ ] 21 Dec: final runs launched on the cluster.
- [ ] 4 Jan: all tables generated; no new experiments after this date.
- [ ] 8 Jan: full draft to co-authors.
- [ ] 12 Jan: OpenReview profiles of all six authors checked as complete and current.
- [ ] 14 Jan: abstract registered; author list final; reciprocal reviewer designated.
- [ ] 19 Jan: internal freeze; two co-authors read as hostile reviewers.
- [ ] 22 Jan: paper submitted, with a day in hand.

**If the cluster is not available by 21 Dec:** the main result drops Gemma-2-2B and runs on rented machines from the $45 reserve. The paper then has three models, with 1.5B as the largest.

## Writing plan

Three sections can be drafted before 18 Dec because their evidence exists, and all three also serve the fallback paper.

### Draft now (17 Nov to 11 Dec)

- [ ] Section 2, setup: the constraint, the multiplier as a price, and BatchTopK as the one-batch, zero-delay case of dual ascent.
- [ ] Section 5, controls: the 13-cell equivalence, the cross-layer gates table, the T4 budget miss.
- [ ] Section 7, related work: the concession paragraph and the novelty statement.

### Figures and tables

| Item | Shows | Source | Placement |
| --- | --- | --- | --- |
| Figure 1 | KL against active share: learned thresholds and every baseline, per model | Gates 1, 3 | Page 1 |
| Figure 2 | Marginal-price spread: SAE latents, neurons under top-k, neurons under learned thresholds | SAE stage 1, gate 2 | Section 4 |
| Figure 3 | Ablation grid: per-layer threshold, per-layer multiplier, static mask, fixed coefficient | Gate 2 | Section 4 |
| Figure 4 | Learned allocation across layers, with seed agreement | Gate 2 | Section 4 |
| Figure 5 | Faithfulness against circuit size, with the re-initialised control | Gate 4 | Section 6 |
| Table 1 | Main result at matched active share, three seeds, with the transcoder comparison | Gates 1, 3 | Section 3 |
| Table 2 | Controls: single threshold against BatchTopK; cross-layer gates | SAE stages 2 to 5 | Section 5 |
| Table 3 | Runs needed to land within 1% of budget: multiplier, fixed coefficient, quadratic penalty | Gate 2, T4 | Section 5 |
| Appendix | Batch-size sweep; dead latents and the auxiliary loss; the negatives (T5, free gate under KL); cost per arm; all seeds | In hand | Appendix |

### Objections to answer in the text

| Objection | Answer | Where |
| --- | --- | --- |
| "CATS with learned thresholds plus Edge Pruning's Lagrangian" | The ablation grid and the effect size | Section 4 |
| "A fixed coefficient at the final multiplier gives the same solution" | Conceded if true; the run-count table shows what the multiplier saves | Section 5 |
| "The gain vanishes on models where top-k already works" | The 1.5B and 2B results | Section 3 |
| "Sparser is not more interpretable" | Faithfulness against size, not a sparsity curve | Section 6 |
| "A learned mask can construct the mechanism" | Only thresholds are trained; the re-initialised control | Section 6 |
| "GPT-2 small is the hard case, not the representative one" | Four models, with public transcoders on one | Section 3 |
| "The SAE result is only a tie" | Stated as a control: the formulation loses nothing where a projection exists | Section 5 |

### Submission checklist

- [ ] Main text within the page limit (8 pages in 2026; confirm when the 2027 call posts).
- [ ] Anonymised paper and code; the repository name and the earlier ARR submission are not identifiable.
- [ ] Not under review anywhere else on 22 Jan. An ARR January submission of the same manuscript rules ICML out.
- [ ] Reciprocal reviewer designated at abstract registration, and free from 24 Feb to 16 Mar.
- [ ] Impact statement and compute statement written.
- [ ] Tolerance stated wherever the paper says a budget is "hit" (within 1%).

## Budget and compute

The gates fit inside the rented budget with $45 in reserve; the final runs do not, and depend on the co-author cluster.

| Item | Cap (USD) | Basis |
| --- | --- | --- |
| Balance at the interim report (17 Nov, 05:35 UTC) | 196.76 | Account balance |
| Remainder of the dead-latent check, wave 2 | about 6 | Its own projection of $20.50 against $14.16 spent |
| **Available for this plan** | **about 190** |  |
| Gate 0 timing pilot | 5 | One partial run on Qwen2.5-1.5B |
| Gate 1 | 30 | Estimate; re-priced from T3's logs in gate 0 |
| Gate 2 | 15 | Estimate; GPT-2 small only |
| Gate 3 | 70 | Estimate; the least certain line |
| Gate 4 | 25 | Estimate; pilot first |
| **Gate total** | **145** |  |
| Reserve | about 45 | Final runs if the cluster slips |

- **Each cap is a stop.** A gate that reaches its cap reports what it has and does not borrow from the next.
- **Cluster:** needed from 11 Dec for Gemma-2-2B and from 21 Dec for the final runs. Its availability is an open decision below.
- **Cost table for the paper:** GPU-hours per arm are logged in every gate, on one machine class where a ratio is quoted.

## Risks, odds and fallback venues

An ICML acceptance from today is a 5% to 10% outcome by my judgment, and the same work has a better chance at two other venues.

### Odds by gate (judgment, not calculation)

| Gate | Chance it passes | Main reason |
| --- | --- | --- |
| 1 Strong baselines | 65% to 70% | The gap is large and three allocation controls already failed to close it; greedy allocation and high budgets are untested |
| 2 Not reduced to a simpler method | about 80% | Per-layer percentile thresholds did no better than top-k |
| 3 Scale | 45% to 50% | Top-k already works well on large gated models |
| 4 Downstream | 45% to 50% | A task-agnostic mask is scored against task-specific circuit methods |

- **All four pass by 18 Dec:** about 15%. Acceptance from there: 30% to 40%.
- **Gates 1 to 3 pass, gate 4 modest:** about another 12%. Acceptance from there: 15% to 20%.
- **Finishing final runs and writing in five weeks over the holidays:** about 85%.

### Risks and what the plan does about each

| Risk | Sign | Response |
| --- | --- | --- |
| The gain shrinks at scale | Gate 3 lead under 30% | Stop the ICML route on 4 Dec; keep the small-model finding |
| A training-free allocation closes the gap | Gate 1 greedy arm within 15% | Stop on 25 Nov |
| The method reduces to known parts | Gate 2 per-layer or static arm within 15% | Stop on 25 Nov |
| No convincing downstream use | Pilot fails on 28 Nov | Fallback measure; lead author chooses ICML at lower odds or NeurIPS |
| Scooped | A learned neuron mask appears from Goodfire, Transluce, or the ICLR 2027 submissions ReComp and Elastic Decoding | Checked at each read date; cite and differentiate, or move to the controls paper |
| Cluster or Gemma access slips | Not confirmed by 4 Dec | Three models, 1.5B largest, on the reserve |
| Collision with project A | A is alive at its week-5 check on 11 Dec | Earlier rule stands: A takes ICML, this project takes ARR January |
| Absolute KL still too high | No budget under 0.1 nats below 30% active | Stated as a limit; the claim stays relative |

### Fallback venues

| Venue | Deadline | Paper | My odds |
| --- | --- | --- | --- |
| ACL ARR January | 4 Jan 2027 | The controls paper: equivalence with BatchTopK, the cross-layer estimator finding, budget attainment | 25% to 35% for Findings or better |
| NeurIPS 2027 | not announced | The neuron-led paper with four more months | 35% to 40% if gates 1 and 3 pass |
| A workshop | varies | Either of the above, shortened | High |

ARR January and ICML cannot hold the same manuscript, so the 18 Dec decision picks one.

## Decisions needed from the lead author

Six decisions are open; the first two are needed this week.

- [ ] **Does the standing rule on project A still hold?** The Notion plan says that if A is alive at its week-5 check on 11 Dec, this project takes ARR January. ICML's rules allow both papers, so the limit is the lead author's time. If the rule holds, this plan's ICML route exists only if A is dropped. Needed by 20 Nov.
- [ ] **Commit this plan and start gate 0?** Gate 0 is free apart from a $5 pilot. Needed now.
- [ ] **MIB as the downstream target?** Needed before the pilot starts on 25 Nov.
- [ ] **Cluster and Gemma-2-2B access:** who runs it, and from which date? Needed by 4 Dec.
- [ ] **Who is the reciprocal reviewer?** One author with an accepted paper at a listed venue, free from 24 Feb to 16 Mar. Needed by 12 Jan.
- [ ] **Draft the ARR fallback in parallel?** Sections 2, 5 and 7 serve both papers, so the extra cost is small until 18 Dec.

## Sources

- [ICML 2027: reciprocal reviewing and submission quotas](https://icml.cc/Conferences/2027/ReciprocalReviewingAndSubmissionQuotas), read 17 Nov 2026. Deadlines of 14 and 22 Jan, the reviewer rules and the quotas come from this page.
- [ICML 2026 author instructions](https://icml.cc/Conferences/2026/AuthorInstructions), read 17 Nov 2026. The 8-page limit and the anonymity rules are last year's; the 2027 call for papers was not posted when this was written.
- Project results: the reports of 16 and 17 Nov 2026 in the repository, and the Notion project page (last edited 12 Nov 2026).
- Prior art and reviewer expectations: the research notes behind the feasibility report of 12 Nov 2026.
