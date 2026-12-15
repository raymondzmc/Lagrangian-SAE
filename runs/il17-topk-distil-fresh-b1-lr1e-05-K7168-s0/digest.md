# Digest: il17-topk-distil-fresh-b1-lr1e-05-K7168-s0

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K7168-s0
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.clip: (absent) -> placement_free
  - optim.fused: (absent) -> True
  - optim.lr: 3e-05 -> 1e-05
  - optim.matrix_optimizer: (absent) -> adam
  - optim.max_grad_norm: None -> 1.0
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - ... and 7 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.68% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.313 against train_kl_window_mean 0.324 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.325 | 0.292 [+11.2%] | - | 0.261 [+24.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.322 | 0.284 [+13.3%] | - | 0.246 [+30.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.322 | 0.284 [+13.3%] | - | 0.246 [+30.9%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7091 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2300: spike: one training batch at 0.800 nats against a mean of 0.340 before it
- step 3000: spike: one training batch at 0.732 nats against a mean of 0.347 before it
- step 4350: spike: one training batch at 0.849 nats against a mean of 0.319 before it
- step 4450: best validation_kl on the probe batch: 0.303 nats
- step 5000: kept set never stops changing (final rate 0.371 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 2.03 | - | 7170 | 1.00 | 0 |
| 10 | 1.87 | 2.19 | 7170 | 1.00 | 0 |
| 20 | 1.50 | 1.94 | 7170 | 1.00 | 0 |
| 40 | 0.975 | 1.13 | 7170 | 1.00 | 0 |
| 60 | 0.687 | 0.774 | 7170 | 1.00 | 0 |
| 120 | 0.485 | 0.516 | 7170 | 1.00 | 0 |
| 220 | 0.397 | 0.455 | 7170 | 1.00 | 0 |
| 420 | 0.372 | 0.386 | 7170 | 1.00 | 0 |
| 800 | 0.362 | 0.377 | 7170 | 1.00 | 0 |
| 1450 | 0.349 | 0.360 | 7170 | 1.00 | 0 |
| 2700 | 0.322 | 0.331 | 7170 | 1.00 | 0 |
| 5000 | 0.322 | 0.331 | 7170 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 256 | 1.00 | 0 | 0 |
| 1 | 256 | 1.00 | 0 | 0 |
| 2 | 256 | 1.00 | 0 | 0 |
| 3 | 256 | 1.00 | 0 | 0 |
| 4 | 256 | 1.00 | 0 | 0 |
| 5 | 256 | 1.00 | 0 | 0 |
| 6 | 256 | 1.00 | 0 | 0 |
| 7 | 256 | 1.00 | 0 | 0 |
| 8 | 256 | 1.00 | 0 | 0 |
| 9 | 256 | 1.00 | 0 | 0 |
| 10 | 256 | 1.00 | 0 | 0 |
| 11 | 256 | 1.00 | 0 | 0 |
| 12 | 256 | 1.00 | 0 | 0 |
| 13 | 256 | 1.00 | 0 | 0 |
| 14 | 256 | 1.00 | 0 | 0 |
| 15 | 256 | 1.00 | 0 | 0 |
| 16 | 256 | 1.00 | 0 | 0 |
| 17 | 256 | 1.00 | 0 | 0 |
| 18 | 256 | 1.00 | 0 | 0 |
| 19 | 256 | 1.00 | 0 | 0 |
| 20 | 256 | 1.00 | 0 | 0 |
| 21 | 256 | 1.00 | 0 | 0 |
| 22 | 256 | 1.00 | 0 | 0 |
| 23 | 256 | 1.00 | 0 | 0 |
| 24 | 256 | 1.00 | 0 | 0 |
| 25 | 256 | 1.00 | 0 | 0 |
| 26 | 256 | 1.00 | 0 | 0 |
| 27 | 256 | 1.00 | 0 | 0 |

## h. Anomalies

- validation_kl ends +6.2% above its best (step 4450)
