# Digest: il8-topk-distil-fresh-b1-lr1e-05-K4608-s0

## a. Header

- run: il8-topk-distil-fresh-b1-lr1e-05-K4608-s0
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s0
- git commit: 9ad152ae29
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 4608 against K 4608, +0.0%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.19% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.475 against train_kl_window_mean 0.527 over the last 10% of steps (-9.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.528 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.466 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.466 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | - |
| trained numbers (count) | 8191845760 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 850: spike: one training batch at 2.43 nats against a mean of 0.651 before it
- step 1050: spike: one training batch at 2.48 nats against a mean of 0.651 before it
- step 2400: spike: one training batch at 3.57 nats against a mean of 0.569 before it
- step 4500: best validation_kl on the probe batch: 0.465 nats
- step 5000: kept set never stops changing (final rate 0.339 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 5.77 | - | 4610 | 1.00 | 0 |
| 10 | 5.55 | 5.89 | 4610 | 1.00 | 0 |
| 20 | 5.09 | 5.49 | 4610 | 1.00 | 0 |
| 40 | 3.67 | 4.25 | 4610 | 1.00 | 0 |
| 60 | 2.06 | 2.51 | 4610 | 1.00 | 0 |
| 120 | 1.08 | 1.22 | 4610 | 1.00 | 0 |
| 220 | 0.764 | 0.914 | 4610 | 1.00 | 0 |
| 420 | 0.625 | 0.721 | 4610 | 1.00 | 0 |
| 800 | 0.564 | 0.651 | 4610 | 1.00 | 0 |
| 1450 | 0.516 | 0.611 | 4610 | 1.00 | 0 |
| 2700 | 0.489 | 0.552 | 4610 | 1.00 | 0 |
| 5000 | 0.466 | 0.530 | 4610 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 128 | 1.00 | 0 | 0 |
| 1 | 128 | 1.00 | 0 | 0 |
| 2 | 128 | 1.00 | 0 | 0 |
| 3 | 128 | 1.00 | 0 | 0 |
| 4 | 128 | 1.00 | 0 | 0 |
| 5 | 128 | 1.00 | 0 | 0 |
| 6 | 128 | 1.00 | 0 | 0 |
| 7 | 128 | 1.00 | 0 | 0 |
| 8 | 128 | 1.00 | 0 | 0 |
| 9 | 128 | 1.00 | 0 | 0 |
| 10 | 128 | 1.00 | 0 | 0 |
| 11 | 128 | 1.00 | 0 | 0 |
| 12 | 128 | 1.00 | 0 | 0 |
| 13 | 128 | 1.00 | 0 | 0 |
| 14 | 128 | 1.00 | 0 | 0 |
| 15 | 128 | 1.00 | 0 | 0 |
| 16 | 128 | 1.00 | 0 | 0 |
| 17 | 128 | 1.00 | 0 | 0 |
| 18 | 128 | 1.00 | 0 | 0 |
| 19 | 128 | 1.00 | 0 | 0 |
| 20 | 128 | 1.00 | 0 | 0 |
| 21 | 128 | 1.00 | 0 | 0 |
| 22 | 128 | 1.00 | 0 | 0 |
| 23 | 128 | 1.00 | 0 | 0 |
| 24 | 128 | 1.00 | 0 | 0 |
| 25 | 128 | 1.00 | 0 | 0 |
| 26 | 128 | 1.00 | 0 | 0 |
| 27 | 128 | 1.00 | 0 | 0 |
| 28 | 128 | 1.00 | 0 | 0 |
| 29 | 128 | 1.00 | 0 | 0 |
| 30 | 128 | 1.00 | 0 | 0 |
| 31 | 128 | 1.00 | 0 | 0 |
| 32 | 128 | 1.00 | 0 | 0 |
| 33 | 128 | 1.00 | 0 | 0 |
| 34 | 128 | 1.00 | 0 | 0 |
| 35 | 128 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
