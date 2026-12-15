# Digest: il17-topk-distil-fresh-b1-lr1e-05-K1792-s1

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K1792-s1
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.clip: (absent) -> placement_free
  - optim.fused: (absent) -> True
  - optim.lr: 0.0001 -> 1e-05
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

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.50% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.583 against train_kl_window_mean 0.603 over the last 10% of steps (-3.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.600 | 0.569 [+5.5%] | - | 0.462 [+29.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.588 | 0.551 [+6.7%] | - | 0.449 [+30.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.588 | 0.551 [+6.7%] | - | 0.456 [+29.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1738 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3350: best validation_kl on the probe batch: 0.557 nats
- step 3900: spike: one training batch at 1.17 nats against a mean of 0.584 before it
- step 5000: kept set never stops changing (final rate 0.439 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 |
| 10 | 5.18 | 5.66 | 1790 | 1.00 | 0 |
| 20 | 4.49 | 4.79 | 1790 | 1.00 | 0 |
| 40 | 3.02 | 3.44 | 1790 | 1.00 | 0 |
| 60 | 1.97 | 2.41 | 1790 | 1.00 | 0 |
| 120 | 1.07 | 1.13 | 1790 | 1.00 | 0 |
| 220 | 0.840 | 0.929 | 1790 | 1.00 | 0 |
| 420 | 0.747 | 0.754 | 1790 | 1.00 | 0 |
| 800 | 0.683 | 0.717 | 1790 | 1.00 | 0 |
| 1450 | 0.608 | 0.671 | 1790 | 1.00 | 0 |
| 2700 | 0.590 | 0.621 | 1790 | 1.00 | 0 |
| 5000 | 0.588 | 0.612 | 1790 | 1.00 | 0 |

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

- validation_kl ends +5.5% above its best (step 3350)
