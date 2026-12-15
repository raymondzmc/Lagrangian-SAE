# Digest: il17-topk-distil-fresh-b1-lr1e-05-K1792-s0

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K1792-s0
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +28.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.17 against train_kl_window_mean 1.01 over the last 10% of steps (+16.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.41 | - | - | 0.474 [+196.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.47 | - | - | 0.443 [+231.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 1.47 | - | - | 0.454 [+223.6%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | - | - | 1754 |
| trained numbers (count) | 2032176512 | - | - | 235110400 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3650: spike: one training batch at 1.34 nats against a mean of 0.631 before it
- step 3900: best validation_kl on the probe batch: 0.543 nats
- step 4350: spike: one training batch at 1.65 nats against a mean of 0.590 before it
- step 4500: spike: one training batch at 1.31 nats against a mean of 0.640 before it
- step 5000: kept set never stops changing (final rate 0.592 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 |
| 10 | 5.14 | 5.66 | 1790 | 1.00 | 0 |
| 20 | 4.62 | 4.85 | 1790 | 1.00 | 0 |
| 40 | 3.10 | 3.52 | 1790 | 1.00 | 0 |
| 60 | 2.01 | 2.38 | 1790 | 1.00 | 0 |
| 120 | 1.08 | 1.19 | 1790 | 1.00 | 0 |
| 220 | 0.826 | 0.955 | 1790 | 1.00 | 0 |
| 420 | 0.752 | 0.809 | 1790 | 1.00 | 0 |
| 800 | 0.687 | 0.739 | 1790 | 1.00 | 0 |
| 1450 | 0.629 | 0.695 | 1790 | 1.00 | 0 |
| 2700 | 0.577 | 0.622 | 1790 | 1.00 | 0 |
| 5000 | 1.47 | 1.25 | 1790 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 64.0 | 1.00 | 0 | 0 |
| 1 | 64.0 | 1.00 | 0 | 0 |
| 2 | 64.0 | 1.00 | 0 | 0 |
| 3 | 64.0 | 1.00 | 0 | 0 |
| 4 | 64.0 | 1.00 | 0 | 0 |
| 5 | 64.0 | 1.00 | 0 | 0 |
| 6 | 64.0 | 1.00 | 0 | 0 |
| 7 | 64.0 | 1.00 | 0 | 0 |
| 8 | 64.0 | 1.00 | 0 | 0 |
| 9 | 64.0 | 1.00 | 0 | 0 |
| 10 | 64.0 | 1.00 | 0 | 0 |
| 11 | 64.0 | 1.00 | 0 | 0 |
| 12 | 64.0 | 1.00 | 0 | 0 |
| 13 | 64.0 | 1.00 | 0 | 0 |
| 14 | 64.0 | 1.00 | 0 | 0 |
| 15 | 64.0 | 1.00 | 0 | 0 |
| 16 | 64.0 | 1.00 | 0 | 0 |
| 17 | 64.0 | 1.00 | 0 | 0 |
| 18 | 64.0 | 1.00 | 0 | 0 |
| 19 | 64.0 | 1.00 | 0 | 0 |
| 20 | 64.0 | 1.00 | 0 | 0 |
| 21 | 64.0 | 1.00 | 0 | 0 |
| 22 | 64.0 | 1.00 | 0 | 0 |
| 23 | 64.0 | 1.00 | 0 | 0 |
| 24 | 64.0 | 1.00 | 0 | 0 |
| 25 | 64.0 | 1.00 | 0 | 0 |
| 26 | 64.0 | 1.00 | 0 | 0 |
| 27 | 64.0 | 1.00 | 0 | 0 |

## h. Anomalies

- validation_kl ends +170.5% above its best (step 3900)
