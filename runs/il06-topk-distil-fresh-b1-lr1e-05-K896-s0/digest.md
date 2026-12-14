# Digest: il06-topk-distil-fresh-b1-lr1e-05-K896-s0

## a. Header

- run: il06-topk-distil-fresh-b1-lr1e-05-K896-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s0
- git commit: e11e9305cc
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.fused: (absent) -> True
  - optim.lr: 0.0001 -> 1e-05
  - optim.matrix_optimizer: (absent) -> adam
  - optim.max_grad_norm: None -> 1.0
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - trainable.correction: recon_skip -> None
  - ... and 5 more keys

## b. Hypothesis and predictions

**Hypothesis**

M1 of the published baselines. A masked MLP has no linear path round its kept neurons, which the correction's bypass gives the other arms; training every weight has to route that through attention and the kept neurons.

**Predictions**

- starts as top-k alone with zero fill, far above top-k alone with mean fill
- ends above top-k + trained correction (0.5455) and above the method (0.4557)
- still improving at the last step (the rate does not decay)

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.594 against train_kl_window_mean 0.637 over the last 10% of steps (-6.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.605 | 0.549 [+10.2%] | - | 0.462 [+30.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.582 | 0.539 [+7.9%] | - | 0.441 [+31.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.582 | 0.539 [+7.9%] | - | 0.445 [+30.9%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 888.7 |
| trained numbers (count) | 751984000 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4350: spike: one training batch at 1.95 nats against a mean of 0.727 before it
- step 4950: best validation_kl on the probe batch: 0.581 nats
- step 5000: kept set never stops changing (final rate 0.340 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 8.25 | - | 896 | 1.00 | 0 |
| 10 | 6.26 | 7.02 | 896 | 1.00 | 0 |
| 20 | 5.35 | 5.77 | 896 | 1.00 | 0 |
| 40 | 4.12 | 4.24 | 896 | 1.00 | 0 |
| 60 | 2.89 | 3.13 | 896 | 1.00 | 0 |
| 120 | 1.45 | 1.51 | 896 | 1.00 | 0 |
| 220 | 1.07 | 1.09 | 896 | 1.00 | 0 |
| 420 | 0.914 | 0.911 | 896 | 1.00 | 0 |
| 800 | 0.815 | 0.814 | 896 | 1.00 | 0 |
| 1450 | 0.717 | 0.751 | 896 | 1.00 | 0 |
| 2700 | 0.639 | 0.659 | 896 | 1.00 | 0 |
| 5000 | 0.582 | 0.598 | 896 | 1.00 | 0 |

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
