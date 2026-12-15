# Digest: il17-topk-distil-fresh-b1-lr1e-05-K7168-s42

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K7168-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction none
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
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +2.02% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.307 against train_kl_window_mean 0.327 over the last 10% of steps (-6.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.323 | 0.295 [+9.4%] | - | 0.258 [+25.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.306 | 0.273 [+12.0%] | - | 0.248 [+23.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.306 | 0.273 [+12.0%] | - | 0.249 [+23.1%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7043 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1450: spike: one training batch at 0.728 nats against a mean of 0.356 before it
- step 2050: spike: one training batch at 0.753 nats against a mean of 0.349 before it
- step 2950: spike: one training batch at 0.695 nats against a mean of 0.335 before it
- step 4300: best validation_kl on the probe batch: 0.296 nats
- step 5000: kept set never stops changing (final rate 0.358 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 2.03 | - | 7170 | 1.00 | 0 |
| 10 | 1.84 | 2.14 | 7170 | 1.00 | 0 |
| 20 | 1.51 | 1.84 | 7170 | 1.00 | 0 |
| 40 | 0.949 | 1.19 | 7170 | 1.00 | 0 |
| 60 | 0.698 | 0.815 | 7170 | 1.00 | 0 |
| 120 | 0.498 | 0.504 | 7170 | 1.00 | 0 |
| 220 | 0.404 | 0.445 | 7170 | 1.00 | 0 |
| 420 | 0.376 | 0.390 | 7170 | 1.00 | 0 |
| 800 | 0.342 | 0.379 | 7170 | 1.00 | 0 |
| 1450 | 0.331 | 0.359 | 7170 | 1.00 | 0 |
| 2700 | 0.314 | 0.334 | 7170 | 1.00 | 0 |
| 5000 | 0.306 | 0.321 | 7170 | 1.00 | 0 |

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

- none flagged
