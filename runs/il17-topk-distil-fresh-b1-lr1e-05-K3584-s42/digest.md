# Digest: il17-topk-distil-fresh-b1-lr1e-05-K3584-s42

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.75% of itself over the last 10% of steps)
- train-validation gap: validation_kl 2.92 against train_kl_window_mean 2.76 over the last 10% of steps (+5.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 2.78 | 0.405 [+585.8%] | - | 0.349 [+696.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 3.00 | 0.380 [+689.8%] | - | 0.314 [+856.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 3.00 | 0.380 [+689.8%] | - | 0.311 [+863.8%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3537 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2050: best validation_kl on the probe batch: 0.412 nats
- step 2900: spike: one training batch at 1.86 nats against a mean of 0.588 before it
- step 3000: spike: one training batch at 3.30 nats against a mean of 1.00 before it
- step 5000: kept set never stops changing (final rate 0.232 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 3.62 | - | 3580 | 1.00 | 0 |
| 10 | 3.19 | 3.64 | 3580 | 1.00 | 0 |
| 20 | 2.65 | 3.18 | 3580 | 1.00 | 0 |
| 40 | 1.57 | 2.04 | 3580 | 1.00 | 0 |
| 60 | 1.12 | 1.32 | 3580 | 1.00 | 0 |
| 120 | 0.721 | 0.762 | 3580 | 1.00 | 0 |
| 220 | 0.591 | 0.643 | 3580 | 1.00 | 0 |
| 420 | 0.507 | 0.566 | 3580 | 1.00 | 0 |
| 800 | 0.483 | 0.523 | 3580 | 1.00 | 0 |
| 1450 | 0.450 | 0.492 | 3580 | 1.00 | 0 |
| 2700 | 0.581 | 0.512 | 3580 | 1.00 | 0 |
| 5000 | 3.00 | 2.79 | 3580 | 1.00 | 0 |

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

## h. Anomalies

- validation_kl ends +628.8% above its best (step 2050)
