# Digest: il05-topk-rcorr-fresh-b1-lr0.0001-K1536-s1

## a. Header

- run: il05-topk-rcorr-fresh-b1-lr0.0001-K1536-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 64 neurons a layer is 1.32% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 1536.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ...

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 1536 against K 1536, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.55% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.678 against train_kl_window_mean 0.709 over the last 10% of steps (-4.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.709 | 0.709 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.675 | 0.675 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.675 | 0.675 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1536 | 1536 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1950: spike: one training batch at 2.01 nats against a mean of 1.00 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2350: bypass matrix at 90% of its final norm
- step 2450: re-mixing matrix at 90% of its final change
- step 3300: spike: one training batch at 2.26 nats against a mean of 0.826 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.671 nats
- step 5000: kept set never stops changing (final rate 0.257 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.43 | - | 1540 | 1.00 | 0 | 0 |
| 10 | 3.28 | 3.97 | 1540 | 1.00 | 0.117 | 0.0132 |
| 20 | 2.65 | 2.81 | 1540 | 1.00 | 0.277 | 0.0266 |
| 40 | 1.93 | 1.87 | 1540 | 1.00 | 0.619 | 0.0427 |
| 60 | 1.62 | 1.62 | 1540 | 1.00 | 0.962 | 0.0514 |
| 120 | 1.44 | 1.49 | 1540 | 1.00 | 2.21 | 0.0693 |
| 220 | 1.28 | 1.32 | 1540 | 1.00 | 3.71 | 0.0867 |
| 420 | 1.19 | 1.27 | 1540 | 1.00 | 5.81 | 0.109 |
| 800 | 1.09 | 1.07 | 1540 | 1.00 | 8.31 | 0.126 |
| 1450 | 1.03 | 1.14 | 1540 | 1.00 | 11.7 | 0.149 |
| 2700 | 0.806 | 0.811 | 1540 | 1.00 | 15.2 | 0.172 |
| 5000 | 0.675 | 0.714 | 1540 | 1.00 | 16.4 | 0.178 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.431 | 0.370 | 0.199 | 0.508 | 3.00 | 2.89 |
| 1 | 64.0 | 0.345 | 0.473 | 0.182 | 0.114 | 2.71 | 2.18 |
| 2 | 64.0 | 0.367 | 0.431 | 0.201 | 0.0863 | 2.24 | 2.31 |
| 3 | 64.0 | 0.510 | 0.358 | 0.132 | 0.0634 | 2.83 | 2.32 |
| 4 | 64.0 | 0.531 | 0.319 | 0.150 | 0.0536 | 2.90 | 2.30 |
| 5 | 64.0 | 0.508 | 0.311 | 0.181 | 0.0492 | 3.21 | 2.32 |
| 6 | 64.0 | 0.546 | 0.295 | 0.158 | 0.0469 | 3.26 | 2.39 |
| 7 | 64.0 | 0.537 | 0.290 | 0.174 | 0.0443 | 3.30 | 2.42 |
| 8 | 64.0 | 0.525 | 0.319 | 0.156 | 0.0437 | 3.34 | 2.43 |
| 9 | 64.0 | 0.559 | 0.319 | 0.121 | 0.0414 | 3.26 | 2.40 |
| 10 | 64.0 | 0.504 | 0.331 | 0.165 | 0.0381 | 2.99 | 2.42 |
| 11 | 64.0 | 0.571 | 0.327 | 0.102 | 0.0438 | 3.15 | 2.47 |
| 12 | 64.0 | 0.495 | 0.354 | 0.151 | 0.0399 | 3.23 | 2.54 |
| 13 | 64.0 | 0.532 | 0.339 | 0.129 | 0.0471 | 3.41 | 2.61 |
| 14 | 64.0 | 0.533 | 0.323 | 0.144 | 0.0454 | 3.40 | 2.67 |
| 15 | 64.0 | 0.532 | 0.270 | 0.198 | 0.0554 | 3.39 | 2.76 |
| 16 | 64.0 | 0.600 | 0.204 | 0.197 | 0.0569 | 3.62 | 2.88 |
| 17 | 64.0 | 0.584 | 0.221 | 0.195 | 0.0410 | 4.07 | 2.94 |
| 18 | 64.0 | 0.586 | 0.233 | 0.180 | 0.0433 | 4.16 | 3.03 |
| 19 | 64.0 | 0.574 | 0.187 | 0.239 | 0.0606 | 4.06 | 3.23 |
| 20 | 64.0 | 0.576 | 0.152 | 0.272 | 0.0590 | 4.08 | 3.40 |
| 21 | 64.0 | 0.514 | 0.141 | 0.345 | 0.0603 | 4.00 | 3.62 |
| 22 | 64.0 | 0.524 | 0.127 | 0.349 | 0.0913 | 3.38 | 3.81 |
| 23 | 64.0 | 0.476 | 0.0427 | 0.481 | 0.150 | 2.43 | 3.56 |

## h. Anomalies

- layer 0 alone costs 0.508 nats, 9.47 times the median layer
