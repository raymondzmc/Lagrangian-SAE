# Digest: il17-topk-distil-fresh-b1-lr1e-05-K896-s0

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K896-s0
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s0
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.735 against train_kl_window_mean 0.773 over the last 10% of steps (-4.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.772 | 0.717 [+7.6%] | - | 0.635 [+21.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.716 | 0.663 [+8.0%] | - | 0.606 [+18.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.716 | 0.663 [+8.0%] | - | 0.614 [+16.5%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 868.3 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 230: spike: one training batch at 3.10 nats against a mean of 1.36 before it
- step 5000: best validation_kl on the probe batch: 0.716 nats
- step 5000: kept set never stops changing (final rate 0.422 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 8.62 | - | 896 | 1.00 | 0 |
| 10 | 7.85 | 7.66 | 896 | 1.00 | 0 |
| 20 | 7.25 | 6.66 | 896 | 1.00 | 0 |
| 40 | 5.00 | 5.10 | 896 | 1.00 | 0 |
| 60 | 3.87 | 4.15 | 896 | 1.00 | 0 |
| 120 | 1.69 | 1.89 | 896 | 1.00 | 0 |
| 220 | 1.23 | 1.36 | 896 | 1.00 | 0 |
| 420 | 1.04 | 1.11 | 896 | 1.00 | 0 |
| 800 | 0.941 | 1.01 | 896 | 1.00 | 0 |
| 1450 | 0.834 | 0.928 | 896 | 1.00 | 0 |
| 2700 | 0.766 | 0.822 | 896 | 1.00 | 0 |
| 5000 | 0.716 | 0.771 | 896 | 1.00 | 0 |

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

## h. Anomalies

- none flagged
