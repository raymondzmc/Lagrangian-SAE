# Digest: il06-topk-distil-fresh-b1-lr1e-05-K3584-s42

## a. Header

- run: il06-topk-distil-fresh-b1-lr1e-05-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 0b856efe65
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction none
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
- ends above top-k + trained correction (0.3317) and above the method (0.2856)
- still improving at the last step (the rate does not decay)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.83% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.331 against train_kl_window_mean 0.334 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.335 | 0.334 [+0.2%] | - | 0.284 [+18.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.330 | 0.318 [+3.8%] | - | 0.273 [+21.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.330 | 0.318 [+3.8%] | - | 0.273 [+21.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3581 |
| trained numbers (count) | 751984000 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1400: spike: one training batch at 0.853 nats against a mean of 0.415 before it
- step 3050: spike: one training batch at 1.54 nats against a mean of 0.361 before it
- step 4950: best validation_kl on the probe batch: 0.322 nats
- step 5000: kept set never stops changing (final rate 0.309 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 2.97 | - | 3580 | 1.00 | 0 |
| 10 | 2.68 | 2.75 | 3580 | 1.00 | 0 |
| 20 | 2.25 | 2.45 | 3580 | 1.00 | 0 |
| 40 | 1.42 | 1.54 | 3580 | 1.00 | 0 |
| 60 | 1.00 | 1.10 | 3580 | 1.00 | 0 |
| 120 | 0.665 | 0.691 | 3580 | 1.00 | 0 |
| 220 | 0.558 | 0.559 | 3580 | 1.00 | 0 |
| 420 | 0.475 | 0.482 | 3580 | 1.00 | 0 |
| 800 | 0.429 | 0.449 | 3580 | 1.00 | 0 |
| 1450 | 0.397 | 0.410 | 3580 | 1.00 | 0 |
| 2700 | 0.363 | 0.376 | 3580 | 1.00 | 0 |
| 5000 | 0.330 | 0.335 | 3580 | 1.00 | 0 |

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

- none flagged
