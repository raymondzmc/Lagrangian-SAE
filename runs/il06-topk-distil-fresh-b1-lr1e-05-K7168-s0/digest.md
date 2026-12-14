# Digest: il06-topk-distil-fresh-b1-lr1e-05-K7168-s0

## a. Header

- run: il06-topk-distil-fresh-b1-lr1e-05-K7168-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
- git commit: e11e9305cc
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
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
- ends above top-k + trained correction (0.2539) and above the method (0.2252)
- still improving at the last step (the rate does not decay)

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.241 against train_kl_window_mean 0.245 over the last 10% of steps (-1.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.243 | 0.254 [-4.6%] | - | 0.229 [+6.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.239 | 0.246 [-2.8%] | - | 0.224 [+6.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.239 | 0.246 [-2.8%] | - | 0.222 [+7.3%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7104 |
| trained numbers (count) | 751984000 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1800: spike: one training batch at 0.580 nats against a mean of 0.284 before it
- step 3400: spike: one training batch at 0.680 nats against a mean of 0.262 before it
- step 4900: best validation_kl on the probe batch: 0.235 nats
- step 5000: kept set never stops changing (final rate 0.286 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 1.63 | - | 7170 | 1.00 | 0 |
| 10 | 1.50 | 1.58 | 7170 | 1.00 | 0 |
| 20 | 1.24 | 1.41 | 7170 | 1.00 | 0 |
| 40 | 0.793 | 0.891 | 7170 | 1.00 | 0 |
| 60 | 0.582 | 0.652 | 7170 | 1.00 | 0 |
| 120 | 0.431 | 0.462 | 7170 | 1.00 | 0 |
| 220 | 0.362 | 0.375 | 7170 | 1.00 | 0 |
| 420 | 0.321 | 0.327 | 7170 | 1.00 | 0 |
| 800 | 0.299 | 0.305 | 7170 | 1.00 | 0 |
| 1450 | 0.276 | 0.295 | 7170 | 1.00 | 0 |
| 2700 | 0.253 | 0.265 | 7170 | 1.00 | 0 |
| 5000 | 0.239 | 0.241 | 7170 | 1.00 | 0 |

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
