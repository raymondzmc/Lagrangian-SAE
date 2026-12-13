# Neuron mask plan: fix high-share training, then test usefulness

Nov 23, 2026 · @Raymond

This plan has two parts. Part 1 finds why the learned mask's training degrades at 30% and 50% of neurons on Qwen, and replaces the two-rate workaround with one recipe by 1 Dec. Part 2 tests whether the masked neurons are useful for understanding the model, beyond staying close to its output, with a read-out on 11 Dec. The SAE and transcoder results move to one appendix section.

## Summary

Part 1 is capped at $15 and should end with one training recipe on 1 Dec; Part 2 is capped at $19 and ends with a read-out on 11 Dec.

- **Part 1, the problem:** at 30% and 50% of neurons active on Qwen, training at the original rate makes the mask worse. A rate ten times smaller fixes it but is slightly worse at 5%, so the method now trains twice and picks.
- **Part 1, the goal:** find the cause from how training behaves, and replace "train twice and pick" with one recipe that also works on a model it was not tuned on.
- **Part 2, the problem:** every result so far measures how close the masked model's output stays to the original's. Nothing yet shows the masked neurons are useful for understanding the model.
- **Part 2, the goal:** five tests of usefulness, ordered by cost. The first three use runs that already exist and start alongside Part 1.
- **Paper:** the neuron mask is the whole main text. SAE and transcoder results become one appendix section, with no new runs.
- **Money:** caps total $34. Credit was $100.85 on 23 Nov, with about $9 approved or awaiting approval for jobs outside this plan.
- **Limits of this plan:** it was written without sight of the code or logs. Costs and dates are estimates, and step 1 checks several things assumed here.

### Terms

| Term | Meaning |
| --- | --- |
| Share | The percentage of MLP neurons active on a token, averaged over tokens |
| Threshold | A neuron's learned cut-off; the neuron counts as active only above it |
| KL | How far the masked model's output is from the original's; lower is better |
| Matched count | Every method is scored at the same number of active neurons |
| Rate | The size of each adjustment to the thresholds during training |

## Timeline

&#91;embedded content: plan timeline · six stages, two decision dates\]

Part 2's first stage runs alongside Part 1 because it uses runs that already exist; the task and circuit tests wait for the recipe. Stage D, on the co-author cluster, is not dated and is not drawn.

## Rules for both parts

Every rule and prediction below is committed with the plan file before the first run of its step.

- **Scoring:** every comparison is made at a matched count on held-out data.
- **Seeds:** 42, 0 and 1 for anything reported. Seed 42 alone for diagnostics and pilots.
- **Caps:** each step has a cap, and a cap is a stop. A step that reaches it reports what it has.
- **One round per step:** no second grid after a result is seen.
- **Machines:** each is checked 20 minutes after launch and dropped if still in set-up.
- **Kept from every run:** the final checkpoint and the per-step logs.
- **Deviations:** anything changed after the plan is committed is listed in the report as decided with or without the lead author.

## Part 1: what is known, and five possible causes

The failure is in training, not in what the mask can represent, and smaller steps cure the symptom without explaining it.

- **Where it fails:** Qwen2.5-0.5B and 1.5B at 30% and 50%, in all 24 runs at rate 0.1. KL is lowest about 1% into training, climbs two to four times, and partly recovers as the rate decays.
- **Where it works:** GPT-2 small at every share, and Qwen at 2% to 10%.
- **Why it must be training:** the mask ends worse than one threshold per layer, a setting it could copy exactly.
- **The workaround:** at Qwen2.5-0.5B 30%, rate 0.01 gives KL 0.114 against 0.196, with a flat curve. Rate 0.03 gives 0.122.
- **Its cost:** at 5%, rate 0.01 is 3% worse on the 0.5B model and 9% worse on the 1.5B model.
- **Clues:** a narrower kernel made it much worse (KL 0.325). Top-k with the trained correction, which trains no thresholds, also rises during training (x1.56).
- **Not a clue:** more momentum did not help. Momentum delays steps without shrinking their total, so this result does not separate the causes below.

| # | Possible cause | In plain words |
| --- | --- | --- |
| 1 | Noise | Each neuron's training signal flips direction from batch to batch, and the optimiser takes near-full steps anyway |
| 2 | Wrong signal | The estimated direction for a threshold is wrong on average, not just noisy |
| 3 | Steps too large | The direction is right, but one step at rate 0.1 moves so many tokens across thresholds that the loss goes up |
| 4 | Count control | The multiplier that holds the count and the thresholds push against each other |
| 5 | Not the thresholds | Something in the loss or data on Qwen at light damage, such as a few tokens dominating, since the correction arm rises too |

More than one can be true. The tests below are chosen so that each cause predicts a different result.

## Part 1, step 1: reads on what already exists (24 Nov, cap $1)

Six reads need no training, only scoring of saved checkpoints and logs.

| Read | How | What it settles |
| --- | --- | --- |
| Units | Per layer: the threshold at 30% against the neuron's activation scale; whether the rate and the kernel width are absolute or relative; the share of a neuron's tokens inside the kernel band. For Qwen at 30%, Qwen at 5% and GPT-2 at 30% | Whether a step of 0.1 or a kernel of 0.2 means something very different on Qwen at 30% |
| Damage against rate | From the runs at 0.01, 0.03 and 0.1: peak training KL above its lowest point, against the rate | Growth in proportion to the rate points to noise; a jump between two rates points to steps too large |
| Count control | The multiplier and the active count during the climb | Whether cause 4 is in play |
| Which tokens | On the final rate-0.1 and rate-0.01 masks: the share of total KL that comes from the worst 1% of tokens, and KL by position in the context | Whether cause 5 is in play |
| The correction arm | Score the top-k plus correction run on fixed validation data at several points in training | Whether its x1.56 rise is real |
| Where the damage sits | Take the rate-0.1 mask. Swap one layer's thresholds for the rate-0.01 mask's, re-match the count, and record the KL recovered. Then swap only the per-layer shares, and only the pattern within layers | Which layers carry the damage, and whether budget moved between layers or the choice within layers went wrong |

- **To confirm in the code:** position 0 is excluded from the KL and the count on Qwen. As far as I know its tokenizer adds no start token, so the first position can behave oddly.
- **If a read needs checkpoints that were not saved:** it moves to step 2, where one rerun saves them.

## Part 1, step 2: tests that separate the causes (24 to 26 Nov, cap $5)

One test does most of the separating, and four smaller ones check it. All use Qwen2.5-0.5B at 30%, seed 42, unless stated.

### The one-step test

1. Freeze a set of thresholds.
2. Let the optimiser watch 100 batches without moving anything, so its running averages are warm.
3. Apply one step at a chosen rate, measure the change in KL on fixed validation data at a matched count, then undo the step.
4. Repeat for 20 batches, and for rates 0.003, 0.01, 0.03, 0.1 and 0.3.

The result is a curve of the average change in KL against the rate. The rate at which a step stops helping and starts hurting is the critical rate.

The step is taken in three versions:

| Version | The step uses |
| --- | --- |
| A, real | One batch, with the optimiser's own scaling, as in training |
| B, averaged | The signal averaged over 200 batches, with the optimiser's scaling |
| C, raw | The averaged signal applied directly, as a very small move along it |

| Result | Cause it points to |
| --- | --- |
| C does not lower KL even for the smallest move | 2, wrong signal |
| B lowers KL at small rates and raises it at 0.1 | 3, steps too large |
| B is fine at 0.1 but A raises KL | 1, noise |

- **Where:** from two starting points on Qwen2.5-0.5B at 30% (the starting mask and the good rate-0.01 mask), and on two healthy cells for comparison: Qwen2.5-0.5B at 5% and GPT-2 small at 30%.
- **Prediction, fixed now:** version A's critical rate is below 0.1 only on Qwen at 30%.
- **Also recorded at each cell's critical rate:** the share of token-and-neuron pairs that flip in one step, and the relative change in each neuron's count. Step 3 uses these.

### Supporting tests

| Test | How | Reading |
| --- | --- | --- |
| Instrumented run | Rerun rate 0.1 with 20 checkpoints. Log per neuron: how often its update reverses direction; its net movement against the total distance it travelled; the agreement between the signal from two halves of one batch | Frequent reversals, small net movement and low agreement mean noise. The opposite means a consistent push |
| Averaging | Average the thresholds over the checkpoints of the high-rate phase, and score that one mask | Much better than any single checkpoint means the thresholds jitter around a good solution |
| Stay or leave | Start from the good rate-0.01 mask and train at a constant 0.1 for 1,000 steps. Separately, start from the worst checkpoint and train at 0.01 | If the good mask degrades, the problem is staying at a good solution, not reaching it. If the bad one returns quickly to about 0.114, nothing was lost for good |
| One suspect removed | Four runs at rate 0.1, each with one change: the multiplier frozen at its final value; four times the batch, paired with a run at rate 0.05; kernel width 0.4; per-token KL clipped at its 99th percentile | The change that removes the rise names the cause. Under noise, by my estimate, four times the batch should behave like half the rate |

**Early exit:** if the one-step test gives a clear answer, skip the "one suspect removed" runs for the causes it has cleared.

## Part 1, step 3: fixes, and the rule for "resolved" (26 to 28 Nov, cap $3)

The candidate fixes are listed now, so that none is invented after the results are seen. The diagnosis picks at most three to try.

| If the cause is | Candidate fix |
| --- | --- |
| 1, noise | Ship the average of the thresholds over the last half of training, not the last 5%. Or shrink each neuron's step by how consistently its signal points one way |
| 2, wrong signal | Set the kernel width per neuron from its own activation spread, so that a fixed number of tokens fall inside it. Or estimate a neuron's effect from both its on and its off state |
| 3, steps too large | Set the rate from the one-step test before training, as a fixed fraction of the critical rate. Or cap how much of the mask may change in one step |
| 4, count control | Scale the multiplier's step by how sensitive the count is, as the SAE controller did |
| 5, not the thresholds | Clip the per-token loss; exclude position 0 |
| Nothing clear | One middle rate (0.03) for twice the steps, which costs the same as training twice and picking |

- **What to cap, for cause 3:** the quantity from step 2 whose value at the critical rate is the same across the three cells.
- **A cheap check on setting the rate from the one-step test:** in every cell where both rates were trained, does the test pick the rate that validation picked? There will be 12 such cells once the 21 pending runs finish.
- **Pilots:** each chosen fix on one seed at Qwen2.5-0.5B 30% and 5%, at most 6 runs. The fix that best meets conditions 1 to 3 below goes to step 4.

### "Resolved" means all four

1. **One recipe.** No choosing between trained runs. A measurement made before training, such as the one-step test, may be part of the recipe.
2. **High shares work.** On Qwen2.5-0.5B at 30% and 50%, KL is no more than 2% above the rate-0.01 result (0.114 and 0.029), in every seed. After warm-up, training KL never rises more than 10% above its lowest point so far.
3. **Low shares are not broken.** On Qwen2.5-0.5B at 5%, KL is no more than 2% above the rate-0.1 result (0.879).
4. **It transfers.** With every constant fixed on Qwen2.5-0.5B, conditions 2 and 3 hold on Qwen2.5-1.5B (0.076 at 30%, 0.712 at 5%) and on GPT-2 small (0.058 at 30%, 0.324 at 5%).

**Reported, not required:** whether the recipe reaches 30% below the best untrained mask at 30% on Qwen. That is KL 0.106 on the 0.5B model and 0.068 on the 1.5B model, and it would lift the high-share limit under the original rule.

## Part 1, step 4: confirmation, and what carries to larger models (28 Nov to 1 Dec, cap $6)

The chosen recipe is confirmed on seven cells with three seeds each, 21 runs, two of the three models being ones it was not tuned on.

| Model | Shares | Role |
| --- | --- | --- |
| Qwen2.5-0.5B | 5%, 30%, 50% | The model the recipe was tuned on |
| Qwen2.5-1.5B | 5%, 30% | Held out: same family, larger |
| GPT-2 small | 5%, 30% | Held out: different design |

- **If resolved on 1 Dec:** the recipe replaces "train at two rates and pick" in the method section, and every later run uses it.
- **If not resolved:** keep the two-rate procedure, report the cause as open, and go on. Part 2 and the larger models are not held up.

### What goes with the method to every larger model

- **The one-step test,** run before training on each new model and share. It takes minutes and shows whether the rate is safe before money is spent on a full run.
- **The logging from the instrumented run,** switched on in every run, so a repeat of the problem is seen as it happens.
- **One appendix figure:** training curves before and after the fix, and the one-step curves for a failing and a healthy cell.

## Part 2: what "useful" means for a neuron mask

In this method the features are the model's own neurons, each counted as active only above its threshold, and five questions decide whether that view is useful.

| # | Question | Test | Stage | Needs |
| --- | --- | --- | --- | --- |
| 1 | What does the mask keep that simpler methods drop? | Swap sets | A | Existing runs |
| 2 | Why does the trained correction do so well, and is the result still the model's own neurons? | Taking the correction apart | A | Existing runs, plus 6 short runs |
| 3 | Does a neuron do the same job in the masked model as in the original? | Role transfer | A | Existing runs |
| 4 | Does the masked model still do tasks? | Benchmarks, and the faithful share | B | Part 1's recipe |
| 5 | Does the mask give smaller circuits for the same faithfulness? | A standard circuit benchmark (MIB) | C | Part 1's recipe |

### How the usual SAE feature tests carry over

| Test used for SAE features | Version for the neuron mask | In this plan |
| --- | --- | --- |
| Loss recovered when spliced into the model | KL and loss with the mask applied | Done |
| Downstream task performance | Benchmark accuracy with the mask applied | Stage B |
| Circuits and attribution graphs | Faithfulness against circuit size | Stage C |
| Sparse probing | Probes on the masked activations | Stage D, as a check only |
| Automated explanation scores | Whether kept activations are easier to describe | Stage D, as a check only |
| SCR, TPP, steering, unlearning | Not used | Recent audits found these unreliable or insensitive to sparsity |

Questions 2 and 3 have no SAE counterpart. An SAE is a separate model laid over the original; the mask is the original model with parts switched off, so it can be asked whether its parts still behave as they did.

## Part 2, stage A: three reads on runs that exist (24 to 28 Nov, cap $4)

Stage A needs almost no training, and it meets the paper's biggest threat, the trained correction, with measurements instead of an argument. It uses GPT-2 small and Qwen2.5-0.5B at 5% and 10%, where training already works, so it runs alongside Part 1.

### A1. What the mask keeps

At a matched count, every active pair of token and neuron falls into one of three groups: kept by both the learned mask and top-k, kept by the mask only, or kept by top-k only.

- The size of each group, by layer.
- How large the activations are in each group.
- KL with only the shared group active, then with each one-sided group added.
- Whether the mask-only group sits in a few neurons, and in which layers.
- Agreement of the thresholds across seeds, and with per-neuron attribution scores.

**Expectation, fixed now:** mask-only activations are smaller than top-k-only ones, but each is worth more KL. There is no pass rule. This is the paper's figure on where the gain comes from, and it answers the standing objection that weak activations are thrown away without evidence.

### A2. Taking the correction apart

The published correction does two things. It re-mixes each layer's output, and it adds a direct linear route from the layer's input to its output that bypasses the neurons.

- The share of each layer's output that travels by the bypass.
- KL of the corrected model with the bypass switched off at test time.
- Two trained ablations: bypass only (the eight earlier pilots), and re-mixing only (new: Qwen2.5-0.5B and GPT-2 small at 5%, three seeds, 6 runs).
- How far the re-mixing turns each neuron's output direction away from its original direction.

**Rule, fixed now:** the bypass carries the correction's advantage if the re-mixing-only arm is not at least 15% below the learned mask's KL on Qwen2.5-0.5B at 5%, in every seed.

- **If the bypass carries it:** the correction wins through computation that is not in the neuron basis. The paper reports the bypass as unexplained computation, as SAE papers report their error term, and says that "equal active neurons" is not a like-for-like comparison.
- **If re-mixing alone wins:** the correction is the better method at low shares inside the neuron basis, and the paper concedes that plainly.

### A3. Role transfer

A masked model is a useful stand-in only if what is learned about a neuron there is also true in the original.

1. Sample 1,000 neurons per model, spread over layers, and 100 held-out contexts.
2. For each neuron, switch it off at the tokens where the masked model has it active. Do this once in the original model and once in the masked model.
3. Compare the two changes in the output: by size (rank agreement across neurons) and by direction (similarity of the change in the output scores).

- **Arms:** the learned mask, top-k, the best untrained mask, top-k plus correction, and mask plus correction.
- **Rule, fixed now:** the learned mask is the more faithful stand-in if its direction agreement is at least 0.05 above that of top-k plus correction, in every seed, at 5% on both models.
- **If the correction scores as well or better:** "it does not change the model" has no measured benefit here, and the paper says so.

## Part 2, stage B: does the masked model still do tasks? (1 to 4 Dec, cap $5)

Stage B turns KL into a number a reader can use: the lowest share at which the model still performs.

- **Models:** Qwen2.5-0.5B and 1.5B. GPT-2 small is too weak for these benchmarks and appears in stage C only.
- **Shares:** those already trained, plus 20% on both models as a new cell (6 training runs), so the crossing point can be located.
- **Arms:** the unmasked model, the learned mask, the best untrained mask at each share, and top-k plus correction.
- **Tasks:** zero-shot multiple-choice sets of the kind the activation-sparsity papers report, run with the standard evaluation harness. The exact list is fixed from those papers before any scoring.
- **Generation:** 200 free continuations of 256 tokens, scored by the original model's loss on them and by a repetition rate.

**A catch to handle:** thresholds are fixed, so on new kinds of text the number of active neurons can drift from the trained share. Report the realised share on every task, and score each baseline at that same realised share.

**Headline number, the faithful share:** the lowest share at which average accuracy stays within 2 points of the unmasked model, interpolated between the tested shares.

**Rule, fixed now:** the claim holds if the learned mask's faithful share is lower than the best untrained mask's, on both models, in every seed. The correction's faithful share is reported beside it.

This stage also tests something not yet measured: whether thresholds learned on web text hold on other kinds of text.

## Part 2, stage C: smaller circuits for the same faithfulness? (1 to 10 Dec, cap $10)

Stage C is the full version of the pilot stopped on 18 Nov, and it starts with two days of design before any real spending.

### Design check (1 to 2 Dec, $1 of the $10)

The pilot's scores sat on their own size axis and could not be compared with other methods. A shared axis:

- Every method chooses among MLP neurons only; attention is left intact.
- Size is reported two ways: neurons active per token, and distinct neurons used anywhere on the task. For a fixed circuit the two are equal.
- Off neurons take their value from the counterfactual prompt, as the benchmark specifies.

Three faults from the pilot are repaired first:

- [ ] The control on the re-initialised model kept no log or count.
- [ ] The attribution reference used the wrong gradient, and the prompt's loss in place of the answer's.
- [ ] The full-budget check passed by construction; replace it with a check at a middle budget.

The lead author confirms the axis on 2 Dec, before the full runs.

### Full comparison (3 to 10 Dec)

- **Tasks and models:** indirect-object identification, arithmetic and multiple-choice questions from MIB, on GPT-2 small and Qwen2.5-0.5B, three seeds.
- **Our arms:** thresholds trained on the task, which carry the pass rule, and the general mask trained on web text, reported beside them.
- **Baselines, all at neuron level:** attribution ranking (EAP-IG), a fixed learned mask trained so that it reaches its budget, uniform top-k, and random.
- **Scores:** MIB's two summary scores of faithfulness across circuit sizes, on both size axes.

**Rule, fixed now:** pass if the task-trained thresholds are level with or ahead of the best baseline on the per-token axis, on two of three tasks on both models, and the gain is gone on the re-initialised model.

**Expectation, fixed now:** on the distinct-neurons axis the thresholds will look larger than fixed circuits. The paper reports both axes. The claim is narrower than "smaller circuits": a circuit that changes with the input needs fewer neurons per prompt.

The fixed learned mask trained here also repairs the weak static-gate baseline from gate 2.

## Part 2, stage D: later, on the co-author cluster (not dated)

These four tests wait for the cluster, and it is worth asking for only if Part 1 is resolved and stages A to C read well on 11 Dec.

| Test | What | Why it waits |
| --- | --- | --- |
| Transcoders at equal active units | The mask on Gemma-2-2B against the public Gemma Scope transcoders, on KL. The transcoder is a rival sparse view here, not something trained in this project | Gemma's weights need the lead author's login, which stays off rented machines |
| A 4B to 8B model | The main result and the faithful share at the size reviewers work at | Memory and cost |
| Explanation scores | Whether activations above a learned threshold are easier to describe than those kept by top-k at the same firing rate | Needs an explainer model. A check only, because audits find these scores unreliable |
| Sparse probing | Probes on masked activations against raw neurons | A check only; it rarely separates methods |

## Paper structure

The neuron mask fills the main text, and SAEs and transcoders become one appendix section built from results already in hand.

| Section | Content | Fed by |
| --- | --- | --- |
| 1 Introduction | A sparse view of a model in its own neurons, without changing its weights | The main result |
| 2 Method | Per-neuron thresholds, KL to the original model, one budget held by a multiplier, the training recipe | Part 1 |
| 3 Main result | KL against share on three models (four with Gemma-2-2B), against eight untrained masks | Gates 1 and 3, Part 1 |
| 4 Where the gain comes from | The ablations; what the mask keeps | Gate 2, A1 |
| 5 Is it useful? | Tasks and the faithful share; role transfer; circuits | A3, B, C |
| 6 The trained correction | What it does, and the like-for-like comparison | A2, the joint test |
| 7 Related work and limits | Model sizes; absolute KL at low shares | Notes in hand |
| Appendix A | SAEs and transcoders under the same constraint | In hand, no new runs |
| Appendix B | Training behaviour at high shares, and the recipe | Part 1 |
| Appendix C | Full tables; the price read that did not support the one-price idea | In hand |

### Appendix A, contents

- **Equivalence:** dual ascent on one threshold reproduces BatchTopK, within 0.0002 of explained variance in 13 cells, and on a cross-layer transcoder.
- **Budget:** a multiplier lands within 0.4% of the target where a quadratic penalty ends 3% to 27% over.
- **A finding about a published method:** the inference miss of cross-layer BatchTopK comes from how its thresholds are estimated, and one calibrated threshold removes it.
- **Training notes:** batch size against step count; dead latents and the auxiliary loss at high L0.
- **Negatives:** the free gate under a KL fine-tune, and the toy faithfulness test.

One sentence in the method section points to it: the same constraint loses nothing where a simple projection already exists.

**The Lagrangian's place in the main text:** it holds the count in one run, where fixed coefficients missed by 6.5% to 75%. The ablations show it is not the source of the gain, and the text should say so.

## Budget

The caps total $34, against credit of $100.85 on 23 Nov.

| Item | Cap (USD) |
| --- | --- |
| Part 1, step 1: reads | 1 |
| Part 1, step 2: tests | 5 |
| Part 1, step 3: fixes | 3 |
| Part 1, step 4: confirmation | 6 |
| Part 2, stage A: existing runs | 4 |
| Part 2, stage B: tasks | 5 |
| Part 2, stage C: circuits | 10 |
| **Total** | **34** |

The figures assume about $0.55 per GPU-hour on a rented RTX 4090 including set-up, taken from the agent's recent quotes. Step 1 of each part replaces them with measured costs.

## Decisions needed

- [ ] **Start Part 1 steps 1 and 2, and Part 2 stage A?** Together they are capped at $10 and can begin on 24 Nov.
- [ ] **Appendix, or a separate paper?** Putting the SAE and transcoder results in this paper's appendix means they cannot also be the core of a separate controls paper under review at the same time. Needed before any ARR January draft.
- [ ] **The benchmark list for stage B.** Needed by 1 Dec.
- [ ] **The size axis for circuits:** per token and distinct neurons, MLP neurons only. Needed by 2 Dec.
- [ ] **Venue.** This plan does not depend on it. The 18 Dec go or no-go for ICML in the earlier plan still stands. My advice remains NeurIPS 2027 unless stages A to C come out well.
- [ ] **Cluster.** Ask after the 11 Dec read-out, not before.

## Based on

The agent's reports of 19, 20 and 23 Nov 2026 (the one-document summary, the drift check and joint test, and the three-seed rate results), and the literature notes of 12 Nov 2026. No new literature search was made for this plan.
