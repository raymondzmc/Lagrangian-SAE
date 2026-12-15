# Digest: il8-topk-distil-fresh-b1-lr1e-05-K2304-s42

## a. Header

- run: il8-topk-distil-fresh-b1-lr1e-05-K2304-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.99% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.590 against train_kl_window_mean 0.685 over the last 10% of steps (-13.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.676 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.588 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.588 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 8191845760 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1350: spike: one training batch at 1.70 nats against a mean of 0.804 before it
- step 2500: spike: one training batch at 1.82 nats against a mean of 0.760 before it
- step 4800: best validation_kl on the probe batch: 0.581 nats
- step 5000: kept set never stops changing (final rate 0.350 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 6.70 | - | 2300 | 1.00 | 0 |
| 10 | 6.34 | 6.54 | 2300 | 1.00 | 0 |
| 20 | 5.85 | 6.30 | 2300 | 1.00 | 0 |
| 40 | 5.12 | 5.29 | 2300 | 1.00 | 0 |
| 60 | 3.72 | 4.31 | 2300 | 1.00 | 0 |
| 120 | 1.80 | 2.18 | 2300 | 1.00 | 0 |
| 220 | 1.09 | 1.31 | 2300 | 1.00 | 0 |
| 420 | 0.867 | 1.01 | 2300 | 1.00 | 0 |
| 800 | 0.771 | 0.857 | 2300 | 1.00 | 0 |
| 1450 | 0.722 | 0.793 | 2300 | 1.00 | 0 |
| 2700 | 0.642 | 0.727 | 2300 | 1.00 | 0 |
| 5000 | 0.588 | 0.684 | 2300 | 1.00 | 0 |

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
| 28 | 64.0 | 1.00 | 0 | 0 |
| 29 | 64.0 | 1.00 | 0 | 0 |
| 30 | 64.0 | 1.00 | 0 | 0 |
| 31 | 64.0 | 1.00 | 0 | 0 |
| 32 | 64.0 | 1.00 | 0 | 0 |
| 33 | 64.0 | 1.00 | 0 | 0 |
| 34 | 64.0 | 1.00 | 0 | 0 |
| 35 | 64.0 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
