# Digest: il8-topk-distil-fresh-b1-lr1e-05-K1152-s0

## a. Header

- run: il8-topk-distil-fresh-b1-lr1e-05-K1152-s0
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 1152 against K 1152, +0.0%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.756 against train_kl_window_mean 0.843 over the last 10% of steps (-10.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.843 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.740 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.740 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1152 | - | - | - |
| trained numbers (count) | 8191845760 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2300: spike: one training batch at 2.16 nats against a mean of 0.930 before it
- step 2550: spike: one training batch at 2.08 nats against a mean of 0.941 before it
- step 4800: spike: one training batch at 1.79 nats against a mean of 0.839 before it
- step 5000: best validation_kl on the probe batch: 0.740 nats
- step 5000: kept set never stops changing (final rate 0.391 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 6.91 | - | 1150 | 1.00 | 0 |
| 10 | 6.53 | 7.19 | 1150 | 1.00 | 0 |
| 20 | 6.39 | 6.68 | 1150 | 1.00 | 0 |
| 40 | 5.84 | 5.84 | 1150 | 1.00 | 0 |
| 60 | 5.50 | 5.52 | 1150 | 1.00 | 0 |
| 120 | 3.23 | 3.45 | 1150 | 1.00 | 0 |
| 220 | 1.61 | 1.83 | 1150 | 1.00 | 0 |
| 420 | 1.20 | 1.31 | 1150 | 1.00 | 0 |
| 800 | 1.03 | 1.13 | 1150 | 1.00 | 0 |
| 1450 | 0.914 | 1.03 | 1150 | 1.00 | 0 |
| 2700 | 0.817 | 0.898 | 1150 | 1.00 | 0 |
| 5000 | 0.740 | 0.842 | 1150 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 32.0 | 1.00 | 0 | 0 |
| 1 | 32.0 | 1.00 | 0 | 0 |
| 2 | 32.0 | 1.00 | 0 | 0 |
| 3 | 32.0 | 1.00 | 0 | 0 |
| 4 | 32.0 | 1.00 | 0 | 0 |
| 5 | 32.0 | 1.00 | 0 | 0 |
| 6 | 32.0 | 1.00 | 0 | 0 |
| 7 | 32.0 | 1.00 | 0 | 0 |
| 8 | 32.0 | 1.00 | 0 | 0 |
| 9 | 32.0 | 1.00 | 0 | 0 |
| 10 | 32.0 | 1.00 | 0 | 0 |
| 11 | 32.0 | 1.00 | 0 | 0 |
| 12 | 32.0 | 1.00 | 0 | 0 |
| 13 | 32.0 | 1.00 | 0 | 0 |
| 14 | 32.0 | 1.00 | 0 | 0 |
| 15 | 32.0 | 1.00 | 0 | 0 |
| 16 | 32.0 | 1.00 | 0 | 0 |
| 17 | 32.0 | 1.00 | 0 | 0 |
| 18 | 32.0 | 1.00 | 0 | 0 |
| 19 | 32.0 | 1.00 | 0 | 0 |
| 20 | 32.0 | 1.00 | 0 | 0 |
| 21 | 32.0 | 1.00 | 0 | 0 |
| 22 | 32.0 | 1.00 | 0 | 0 |
| 23 | 32.0 | 1.00 | 0 | 0 |
| 24 | 32.0 | 1.00 | 0 | 0 |
| 25 | 32.0 | 1.00 | 0 | 0 |
| 26 | 32.0 | 1.00 | 0 | 0 |
| 27 | 32.0 | 1.00 | 0 | 0 |
| 28 | 32.0 | 1.00 | 0 | 0 |
| 29 | 32.0 | 1.00 | 0 | 0 |
| 30 | 32.0 | 1.00 | 0 | 0 |
| 31 | 32.0 | 1.00 | 0 | 0 |
| 32 | 32.0 | 1.00 | 0 | 0 |
| 33 | 32.0 | 1.00 | 0 | 0 |
| 34 | 32.0 | 1.00 | 0 | 0 |
| 35 | 32.0 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
