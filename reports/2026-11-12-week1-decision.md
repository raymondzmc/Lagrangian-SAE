# Week-1 decision report

Date: 2026-11-12. All five tests are finished. Each has its own report in this folder;
every number below is from those reports' generated tables.

## 1. The five outcomes against their rules

| Test | Outcome | Rule it was read by | Entry in the decision table |
|---|---|---|---|
| T1 controlled grid | The paper's method (A) is matched by a fixed hinge (B), a linear L0 penalty (D), the uncapped update (E) and itself without the quadratic term. It beats only the quadratic target-L0 recipe (C). BatchTopK beats it at both budgets; A without calibration beats it too. | "B, C and D all match A: ... Contribution 2 is dropped" and "B matches A but C and D do not: ... no path effect". Neither fits exactly (D matches, C does not). | fails (formally mixed: no rule covers B and D matching with C behind; both nearest rules drop contribution 2) |
| T2 allocation | Predicted gain of a global budget over equal budgets: 4.9% to 5.7% of summed error; 7.8% to 10.4% weighted by model loss. | "In between: report the range and treat it as a supporting section." | supporting section |
| T3 neuron mask | Learned thresholds lower KL against uniform top-k by 74%, 84%, 86% on GPT-2 small and 61%, 54%, 41% on Qwen2.5-0.5B (worst seed, at 2%, 5%, 10% of neurons). No untrained control within 38 points. A fixed coefficient matches the multiplier at equal sparsity. | Rule 3: "at least 25%, and at least 10 points more than every untrained control, at two or more budgets: a clear gain." | clear gain |
| T4 published miss | The JumpReLU baseline ends 8% to 27% over its L0 target at k = 10 and 3% to 13% over at k = 20; the multiplier ends within 0.8% in six runs. Cross-layer TopK is on target by construction at equal or slightly lower error. | k = 10: "Anything between (3 to 10% off): partial". k = 20: "within 3% at some coefficients only: ... one run instead of a sweep". | mixed (partial; the miss reproduces in kind and is removed, but a doubled coefficient nearly removes it too) |
| T5 toy faithfulness | A floor on second-layer L0 recovers the two-step circuit in 2 of 10 seeds; per-layer transcoders do in 9 of 10. | "It yields active but spurious layer-1 features: a negative result worth a paragraph." | negative |

## 2. The branch these select

The plan's table, first row: T3 clear gain, T1 any, T4 any: **lead with the neuron basis;
T1 becomes the controlled study.**

T2 and T5 do not select a branch. T2: the global budget stays a supporting section. T5:
the faithfulness constraint does not become a section.

## 3. Does the plan have a chance at ICML?

As the plan stood on 2026-11-11, with the Lagrangian sparsity controller at its centre:
no. Week 1 removed the reasons to use it on dictionaries.

| Planned contribution | After week 1 |
|---|---|
| 1. JumpReLU that hits a stated L0 in one run | True, and weak. The multiplier lands within 1% in T1, T3 and T4. But TopK and BatchTopK hit their L0 by construction with equal or better error (T1, T4), and the penalty it replaces needs a three-run sweep, not a search. |
| 2. Better reconstruction at equal L0 | Gone. Ties BatchTopK at best, and only without the method's own calibration step. |
| 3. Why the training path matters | Gone. A constant coefficient gives the same model. |
| 4(a). A budget for the neuron basis | The one strong result of the week, on two small models. |
| 4(b). JumpReLU cross-layer transcoder in one run | Works, and is no better than cross-layer TopK. |
| 4(c). Faithfulness constraints | Negative on the toy model. |
| 5. Global budget across layers | 2% to 6% in three independent measurements. A section. |

On the branch T3 selects, there is a possible ICML paper, and it is a different paper from
the one planned. Its claim would be: per-neuron thresholds learned against the model's own
output make the neuron basis far more faithful than top-k at the same number of active
neurons. The Lagrangian part would be a convenience inside it (name the budget, get it in
one run); T3 shows a fixed coefficient reaches the same quality.

Whether that paper is strong enough is not established. Four things stand between the
pilot and a submission, in the order I would test them:

1. **Does the gain survive where top-k is already good?** The gain falls from GPT-2 to
   Qwen2.5-0.5B and falls on Qwen as more neurons are kept (61% to 41%). The published
   neuron-basis results are on models of 4B to 35B parameters, where top-k at about 8% of
   neurons is reported to cost a few percent of loss; here it costs 1 to 1.4 nats. If the
   gain keeps shrinking with scale there is no paper. This is the deciding experiment.
2. **Is it new?** Work on activation sparsity for inference speed calibrates thresholds
   (CATS, TEAL, SATS) and trains small corrections against the KL from the dense model
   ("Resting Neurons, Active Insights", arXiv 2512.12744, which also replaces dropped
   activations by a learned constant, close to the mean replacement used here). I found
   no paper that learns per-neuron thresholds by gradient for the neuron basis, on a
   shallow search of about ten queries. Goodfire published on the neuron basis on
   2026-11-10 and fine-tunes the model under a top-k mask; learned thresholds are an
   obvious next step for them.
3. **Is it better than what it would replace?** No transcoder at the same number of
   active units was run, nor fine-tuning under a top-k mask, nor an attribution-ranked
   mask. The masked models are 0.2 to 1.5 nats from the original, which is not a usable
   replacement model. Nothing about the interpretability of the kept neurons was measured.
4. **Time.** ICML's abstract deadline is 2027-01-14 and the paper deadline 2027-01-22:
   ten weeks for a paper whose central experiment has not been run at the scale it needs.

## 4. Recommendation

Take the neuron-basis branch for one more step before committing a venue: run T3's
comparison on one model of 2B to 4B parameters for which published top-k numbers exist,
with a transcoder at equal sparsity beside it.

- If the learned mask still lowers KL by a clear margin there and reaches an absolute
  cost comparable to a transcoder's, aim for ICML with that as the paper and week 1's T1
  and T4 as the controlled study behind the choice of method.
- If the gain is gone, do not submit to ICML. What remains is a short negative-results
  paper (the multiplier, the hinge and a linear penalty are interchangeable at equal L0;
  the quadratic target-L0 penalty trades error for staying on target; threshold
  calibration at initialisation hurts), which is a workshop or ARR short paper at most.

Cost of that step, estimated and not timed: the Qwen2.5-0.5B runs took 0.3 s a step on an
RTX 4090 at 19 GB. A 2B to 4B model needs a 48 GB card and roughly five to ten times the
time per step, so about 40 to 80 GPU-hours for pilots, nine learned masks and the
untrained baselines, plus a transcoder baseline if none is published at matching
sparsity. That fits in the credit that is left. Gemma models need a Hugging Face login
on the rented machine, which is the lead author's call.

The lead author decides; this report recommends.

## 5. What was not verified

- Why the paper reported 0.892 explained variance at k = 16 where this pipeline gives
  0.813 for the same method. The paper's code and runs were set aside before any run and
  T1's reproduction gate was dropped with them.
- Anything on Gemma-2 2B, on Matryoshka dictionaries, or on SAEBench metrics. The paper's
  second headline number (Lagrangian-Matryoshka) was not tested.
- T1's tuned arm C, the transcoder arm and T3's fixed-coefficient sweep on Qwen have one
  seed or are incomplete; each report says where.
- T4 at the published scale. It ran at a thirtieth of the tokens with another optimiser.
- The novelty of learned neuron thresholds, beyond a shallow search.
- Checkpoints: most were left on the rented machines when those were destroyed. On the
  laptop are 10 of T1's 124 (four of arm A's six among them), none of T2's or T4's, 63 of
  117 for T3 on GPT-2 including all nine learned masks, and all of T3's on Qwen and of
  T5's. Every run's config, training log and evaluation are in `runs/`. Re-scoring a T1
  or T4 dictionary means training it again.

## 6. What it cost, and what changed along the way

- Spent on vast.ai: $184.77 of $467.41; $282.64 is left. 402 runs were given to rented
  machines and 390 have results; the 12 without are ten runs I stopped as not worth
  finishing (nine transcoder runs of T1 and one arm-C coefficient that had left its
  target) and two pilots of T4 that were superseded before they ran. No machine is left
  running (checked against the account's instance list at 20:09 UTC).
- Changes to the plan made without the lead author are listed in `STATUS.md` under
  "Changes to the plan". The ones that bear on reading the results: T3 replaces a dropped
  neuron by its mean, not zero; T3's second model is Qwen2.5-0.5B, not Gemma; T3 has two
  controls the plan did not; T1's arm C was first run with a mis-scaled coefficient and
  then swept over four decades; T1's arm D got a fourth coefficient to bracket its
  target; T4's multiplier arm had its budget schedule redesigned after a pilot, and a
  second multiplier design was tried and failed.
- Nothing has been pushed. Branch `rewrite/pipeline` and tag `paper-v1` are local.
