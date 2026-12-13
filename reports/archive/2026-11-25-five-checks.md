# The five checks before stage B and stage C

Plan and rules: `plans/archive/2026-11-25-before-b-and-c.md` (the lead author's five items of 25 Nov, cap $7; item 3 replaced
by the lead author the same day, cap $6; every rule committed before the runs it governs: 9e77fc1, d5c806a, 57d4b3b).
Date: 2026-11-25. Stage B and stage C's full comparison stay on hold.

## 1. Outcome

| Check | Rule | Outcome |
|---|---|---|
| 1. Qwen2.5-0.5B 30%: mask alone against top-k with the tuned correction | beats: lower in every seed, 15% on the mean | **Neither.** The correction is lower in every seed, by 7.3% on the mean |
| 2. Role transfer at 30% | more faithful: 0.05 of direction agreement in every seed | **Neither.** 0.149 against 0.147 |
| 3. What the re-mixing is | "bias and rescale": top-k with offset + scalar within 15% of re-mixing-only | **No.** 1.78 times on Qwen2.5-0.5B, 2.51 times on GPT-2 small (seed 42; the other seeds were not triggered) |
| 3. The mask under the same add-on | leads: 15% below top-k, every seed, both models | **No, preliminary (seed 42).** 41.6% below on GPT-2 small, 14.9% below on Qwen2.5-0.5B |
| 4. Circuit pilot, per-prompt attribution baselines | "ahead per token at small sizes" stands if above both by more than 0.02 at 2%, 5%, 10% | **Withdrawn at all three sizes.** The per-prompt pairs baseline is ahead (0.95 to 1.00 against 0.73 to 0.92) |
| 5a. Noise in the healthy cells | separates if both healthy cells are outside the failing cell's range | **Nothing separates.** The healthy cells show the same random walk |
| 5b. Kernel band at the worst checkpoint | none (a number) | 3.9% of thresholds have under one token a step; the healthy Qwen2.5-0.5B 5% cell has 23% to 29% |

## 2. What was run

| Check | Runs | Commit |
|---|---|---|
| 1 | `nq-topk-uniform+rcorr-lr1e-06-K35016-s42` (pilot); `nq-topk-uniform+rcorr-lr1e-05-K35016-s{0,1}`; seed 42 at 1e-5 is the pilot of 23 Nov; the mask is `nq-M-dual-lr0.01-K35016-s{42,0,1}` (existing) | ad56879, 16380c7 |
| 2 | role transfer, 1,000 neurons, 104 contexts: `nq-M-dual-lr0.01-K35016-s{42,0,1}`, `nql-topk-uniform+rcorr-tuned-K35016-s{42,0,1}`, `nq-topk-uniform-K35016-s42` | ad56879 |
| 3, step 1 | `correction_directions.json` on `nq-topk-uniform+remix-K5832-s{42,0,1}` and `ngl-topk-uniform+remix-K1848-s{42,0,1}` | 5d689b2 |
| 3, step 2 | `{nq,ngl}-topk-uniform+scale-*-s42`, `{nq,ngl}-M-dual+scale-joint-*-s42` (configs in `configs/followup-scale/`) | 5d689b2 |
| 4 | `runs/stC-design-gpt2/prompt_baseline.json`: the design check's saved masks, no training | ad56879 |
| 5a | `nq-M-dual-inst-K5832-s42`, `ng-M-dual-inst-K11064-s42`, each with `noise.json` | ad56879 |
| 5b | `runs/nq-M-dual-snap-K35016-s42/band_occupancy.json`, ten checkpoints | ad56879 |

Every new measurement has unit tests and a mutation check, ran at a token size on the rented machine before its real
job, and was read by an independent reviewer (findings in part 5).

## 3. Results

### Check 1 (test KL at a matched count)

Pilots, seed 42, validation KL at the end (test KL): 1e-6 0.112 (0.114); **1e-5 0.104 (0.106)**; 1e-4 0.186 (0.187);
1e-3 0.656 (0.662). 1e-5 is inside the grid, so no further rate was piloted.

| Arm | Seed 42 | Seed 0 | Seed 1 |
|---|---|---|---|
| Mask alone, rate 0.01 | 0.1138 | 0.1140 | 0.1138 |
| Top-k with the correction, rate 1e-5 | 0.1060 | 0.1053 | 0.1055 |

### Check 2 (direction agreement; 1,000 neurons, 104 contexts)

| Arm | Seed 42 | Seed 0 | Seed 1 | Median neuron | Size rank agreement |
|---|---|---|---|---|---|
| Mask alone | 0.1487 | 0.1489 | 0.1484 | 0.026 | −0.11 |
| Top-k with the tuned correction (doubled length) | 0.1474 | 0.1473 | 0.1473 | 0.027 | −0.13 |
| Uniform top-k, nothing trained (reference) | 0.1373 | | | 0.023 | −0.13 |

### Check 3, step 0 (from the code and the checkpoints)

The off value of every neuron-mask run is the neuron's mean over the calibration tokens (the schema's default is
zero; every config of the plan sets `mean`). The re-mixing-only arm is `y R + b`: the offset b was included and
trained. R is one full square matrix of the residual width a layer, started at the identity, unconstrained.

### Check 3, step 1 (KL at K on 200 validation contexts; in brackets the share of the trained gain kept; means of three seeds, which agree within 0.02 on Qwen2.5-0.5B and 0.04 on GPT-2 small)

| Variant | Qwen2.5-0.5B 5% | GPT-2 small 5% |
|---|---|---|
| Mean replacement, nothing trained | 1.996 | 2.085 |
| Offset only (R = I, b kept) | 1.868 (0.09) | 2.046 (0.02) |
| Offset + least-squares scalar a layer | 1.842 (0.10) | 2.116 (−0.02) |
| Offset + the largest direction of R − I | 1.033 (0.64) | 0.532 (0.82) |
| Offset + 8 directions | 0.798 (0.80) | 0.334 (0.93) |
| Offset + 64 directions | 0.607 (0.93) | 0.240 (0.98) |
| As trained | 0.498 | 0.196 |

The least-squares scalars are 0.95 to 1.03 on Qwen2.5-0.5B and 0.78 to 1.00 on GPT-2 small.

### Check 3, step 2 (test KL at a matched count, seed 42)

| Arm | Qwen2.5-0.5B 5% | GPT-2 small 5% |
|---|---|---|
| Top-k with offset + scalar, trained | 0.903 | 0.495 |
| Learned mask with offset + scalar, trained jointly (count 5,827 and 1,838) | 0.769 | 0.289 |
| Re-mixing-only (existing) | 0.509 | 0.197 |
| Learned mask alone (existing) | 0.879 | 0.324 |
| Top-k alone (existing; GPT-2 from step 1's rows) | 1.933 | about 2.09 |

Top-k with the add-on over re-mixing-only: 1.78 and 2.51 (the 30% condition for seeds 0 and 1 fails on both). The
mask with the add-on over top-k with it: 0.851 and 0.584. Trained scalars: 0.91 to 1.10 (Qwen top-k), 0.98 to 1.07
(Qwen joint), 0.90 to 1.10 (GPT-2 joint), and 0.755 to 1.10 on GPT-2's top-k arm, where 7 of 12 moved by more than
0.15: **flagged, as the plan said, as possibly held back by the rate.**

### Check 4 (faithfulness; GPT-2 small, MIB IOI, 1,000 test prompts, seed 42)

| Share | Task-trained | Per prompt, neurons | Per prompt, pairs | Fixed attribution | Uniform top-k | Per-prompt neurons, distinct: any / half / every prompt |
|---|---|---|---|---|---|---|
| 2% | 0.727 | 0.383 | 0.948 | 0.089 | 0.251 | 15,992 / 193 / 0 |
| 5% | 0.914 | 0.691 | 0.985 | 0.163 | 0.350 | 25,255 / 552 / 0 |
| 10% | 0.924 | 0.852 | 0.996 | 0.354 | 0.437 | 32,815 / 1,306 / 0 |
| 30% | 0.951 | 0.955 | 1.000 | 0.895 | 0.746 | 36,671 / 7,873 / 5 |
| 50% | 0.963 | 0.981 | 1.000 | 0.990 | 0.876 | 36,791 / 17,831 / 31 |

The task-trained, top-k and fixed-attribution columns reproduce the design check's numbers.

### Check 5a (per window between 21 snapshots; rate 0.1, seed 42)

| Measure | Failing cell, Qwen2.5-0.5B 30% | Qwen2.5-0.5B 5% (test KL 0.879) | GPT-2 small 30% (test KL 0.058) |
|---|---|---|---|
| Median reversal rate, windows after the first | 0.129 to 0.137 | 0.108 to 0.124 | 0.145 |
| Median net movement over path | 0.16 to 0.23 | 0.21 to 0.25 | 0.21 to 0.26 |
| Half-batch sign agreement, whole loss (KL alone), at three points | 0.50 to 0.51 | 0.499, 0.504, 0.500 (0.50) | 0.555, 0.524, 0.517 (0.54, 0.53, 0.53) |
| Median path per window, threshold units | 3 to 4.3, 0.45 at the end | 2.7 to 3.3, 0.43 at the end | 0.46 to 0.56, 0.15 at the end |

### Check 5b (scored tokens inside a threshold's kernel band, per training step; 64 validation contexts)

| Checkpoint | Under one a step | None at all | Under ten a step | Median a step |
|---|---|---|---|---|
| Qwen 30%, start | 0.000 | 0.000 | 0.000 | 134 |
| Qwen 30%, rate 0.1, worst (step 1,500) | 0.039 | 0.003 | 0.196 | 100 |
| Qwen 30%, rate 0.1, end | 0.041 | 0.005 | 0.130 | 129 |
| Qwen 30%, rate-0.01 mask | 0.000 | 0.000 | 0.000 | 124 |
| Qwen 5%, start | 0.000 | 0.000 | 0.083 | 21 |
| Qwen 5%, rate 0.1, 30% of training | 0.234 | 0.019 | 0.674 | 3.6 |
| Qwen 5%, rate 0.1, end | 0.294 | 0.048 | 0.652 | 3.6 |
| GPT-2 30%, start | 0.000 | 0.000 | 0.000 | 1,496 |
| GPT-2 30%, rate 0.1, 30% of training | 0.001 | 0.000 | 0.045 | 640 |
| GPT-2 30%, rate 0.1, end | 0.002 | 0.000 | 0.045 | 857 |

A step scores 2,040 tokens on Qwen2.5-0.5B and 8,184 on GPT-2 small.

## 4. What this means for the plan

- **At 30% the mask and the tuned correction are level** (check 1: 7% apart; check 2: the same role transfer). The
  correction's clear lead is at 5%. The paper's concession from stage A holds at low shares and is not a general one.
- **The re-mixing is a change of directions, of low rank.** One direction of R − I a layer carries 64% to 82% of its
  gain and eight carry 80% to 93%; a trained offset and scalar reach 0.90 against 0.51 on Qwen2.5-0.5B. A trained
  offset and scalar are still most of the way from top-k alone (1.93 to 0.90), and bring top-k to within 3% of the
  mask alone (0.879) on Qwen2.5-0.5B, though not on GPT-2 small (0.495 against 0.324): much of what the learned mask gains over mean-replacement top-k, an offset and a scalar a layer
  also gain.
- **Under the same cheap add-on the mask is ahead of top-k** on both models, clearly on GPT-2 small and by 14.9% on
  Qwen2.5-0.5B, one seed. The rule's 15% is missed by 0.1 of a point, so by the rule it does not lead.
- **Stage C's headline is weaker than the design check said.** A per-prompt attribution baseline with the same
  per-token budget is far more faithful than the task-trained mask at every size. The circuit of K neurons a
  prompt is behind the mask up to 10%. What is left for the mask is that it needs no label and no counterfactual
  at test time; the comparison in stage C has to be built around that, or the claim dropped.
- **Part 1's cause is not settled.** R1 found "noise", and noise as measured is the same in cells that train well;
  starved thresholds are far commoner in a healthy cell. What does differ: at Qwen2.5-0.5B 30% a threshold travels
  six times as far a window as on GPT-2 small at 30%, and the good mask there is one that 200 steps at 0.1 destroy.
  The two-rate procedure stands as a recipe without a mechanism.

## 5. Not run, and caveats

- **Spend.** $4.62 by the ledger; the account's credit fell by $4.87 ($55.72 to $50.85), the difference being charges
  the ledger does not hold (storage, bandwidth). By check, from each machine's log: check 1 $0.91; check 2 $2.12;
  check 4 $0.08; check 5 $0.48 (**$3.59 of $7**); check 3 $1.03 of $6, of which $0.05 is the first version's read.
- **Check 3's seeds 0 and 1 were not trained** (the 30% condition failed), so both of its verdicts are on seed 42.
  No rate was tuned for the offset + scalar arms; GPT-2 small's top-k arm is flagged above.
- **Check 3's first version** (R as the identity or one scalar, on 15 checkpoints) had been launched when the
  replacement arrived. Its rows for the re-mixing-only arm are step 1's. On the arms with a bypass (no rule): R = I
  with the bypass kept gives 0.523 against 0.426 as trained on Qwen2.5-0.5B 5%, 0.502 against 0.168 on GPT-2 small 5%,
  and 0.105 against 0.099 at Qwen2.5-0.5B 30%.
- **Check 1's tuning is not symmetric:** four rates for the correction, two for the mask.
- **Check 2** uses 104 contexts (whole batches of 8; "100" would have read 96), and the correction's checkpoints
  are the doubled-length runs (KL 0.101), the mask's the 5,000-step runs (0.114).
- **Check 4's pairs baseline** spends its whole budget on positions after the two prompts diverge (before that the
  attribution is exactly zero), so it has several times K a token where keeping matters, and both per-prompt
  baselines see the scored prompt's answer and counterfactual. One seed.
- **Check 5b** counts scored positions; position 0 (8 of 2,048 tokens a step on Qwen2.5-0.5B) can also give a
  threshold a gradient and is not counted. **Check 5a's** half-batch rule reads the whole-loss agreement.
- The independent review found no fault that makes a number wrong; its other findings are the four caveats above
  and three unguarded edge cases in rule functions that these results do not reach.
- One machine's fetch was refused over a run-name clash (`runs/stC-design-gpt2`); its 20 files were copied by hand
  and compared with the machine's by checksum before it was destroyed.
- The tables above were printed from the run files by one-off reads, not by `scripts/tables.py`.

## 6. Next

The lead author's decision on stages B and C, in the light of checks 3 and 4: whether stage C goes ahead against
the per-prompt baselines, and whether stage B's arms include an offset + scalar a layer on top-k.
