# Digest: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K1536-s1

## a. Header

- run: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K1536-s1
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 64 neurons a layer is 1.32% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 1536.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - trainable.mask.initial_active: 1792.0 -> 1536.0

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 1544 against K 1536, +0.5%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.33% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.618 against train_kl_window_mean 0.644 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.641 | 0.709 [-9.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.615 | 0.675 [-8.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.616 | 0.675 [-8.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1544 | 1536 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2000: output_share_from_bypass at 90% of its final value
- step 2450: bypass matrix at 90% of its final norm
- step 2500: re-mixing matrix at 90% of its final change
- step 3250: active_count within 1% of K from here on
- step 3300: spike: one training batch at 2.46 nats against a mean of 0.753 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.613 nats
- step 5000: kept set never stops changing (final rate 0.266 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.77 | - | 1450 | 0.695 | 0 | 0 |
| 10 | 3.77 | 4.28 | 1080 | 0.594 | 0.115 | 0.0142 |
| 20 | 2.81 | 3.09 | 1340 | 0.655 | 0.272 | 0.0279 |
| 40 | 1.81 | 1.83 | 1480 | 0.672 | 0.602 | 0.0435 |
| 60 | 1.52 | 1.52 | 1470 | 0.692 | 0.927 | 0.0512 |
| 120 | 1.35 | 1.38 | 1590 | 0.726 | 2.29 | 0.0720 |
| 220 | 1.26 | 1.32 | 1530 | 0.734 | 3.85 | 0.0908 |
| 420 | 1.19 | 1.27 | 1540 | 0.733 | 5.68 | 0.103 |
| 800 | 1.01 | 1.03 | 1560 | 0.733 | 8.09 | 0.127 |
| 1450 | 0.898 | 1.01 | 1530 | 0.731 | 11.2 | 0.144 |
| 2700 | 0.764 | 0.751 | 1530 | 0.718 | 14.4 | 0.165 |
| 5000 | 0.616 | 0.645 | 1540 | 0.706 | 15.7 | 0.171 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.4 | 0.521 | 0.256 | 0.223 | 0.464 | 1.67 | 1.57 |
| 1 | 66.1 | 0.418 | 0.371 | 0.212 | 0.0765 | 1.78 | 1.55 |
| 2 | 67.9 | 0.423 | 0.375 | 0.202 | 0.0650 | 2.18 | 2.21 |
| 3 | 67.0 | 0.530 | 0.338 | 0.132 | 0.0551 | 2.82 | 2.28 |
| 4 | 67.0 | 0.544 | 0.308 | 0.148 | 0.0492 | 2.87 | 2.26 |
| 5 | 64.9 | 0.516 | 0.304 | 0.181 | 0.0475 | 3.15 | 2.29 |
| 6 | 63.6 | 0.549 | 0.292 | 0.159 | 0.0454 | 3.20 | 2.37 |
| 7 | 63.2 | 0.539 | 0.286 | 0.175 | 0.0452 | 3.25 | 2.39 |
| 8 | 63.4 | 0.523 | 0.320 | 0.157 | 0.0442 | 3.29 | 2.41 |
| 9 | 63.6 | 0.552 | 0.324 | 0.124 | 0.0450 | 3.20 | 2.38 |
| 10 | 64.3 | 0.497 | 0.333 | 0.170 | 0.0395 | 2.96 | 2.40 |
| 11 | 64.1 | 0.569 | 0.328 | 0.103 | 0.0461 | 3.10 | 2.44 |
| 12 | 64.0 | 0.494 | 0.353 | 0.153 | 0.0425 | 3.24 | 2.51 |
| 13 | 64.0 | 0.532 | 0.339 | 0.130 | 0.0498 | 3.37 | 2.58 |
| 14 | 62.8 | 0.530 | 0.324 | 0.145 | 0.0481 | 3.35 | 2.64 |
| 15 | 64.5 | 0.533 | 0.267 | 0.200 | 0.0601 | 3.32 | 2.72 |
| 16 | 64.2 | 0.600 | 0.201 | 0.199 | 0.0625 | 3.48 | 2.85 |
| 17 | 62.9 | 0.585 | 0.219 | 0.196 | 0.0469 | 3.93 | 2.90 |
| 18 | 62.9 | 0.588 | 0.231 | 0.181 | 0.0493 | 3.99 | 2.97 |
| 19 | 63.4 | 0.575 | 0.186 | 0.239 | 0.0688 | 3.87 | 3.16 |
| 20 | 62.7 | 0.579 | 0.149 | 0.272 | 0.0656 | 3.87 | 3.31 |
| 21 | 64.1 | 0.520 | 0.137 | 0.343 | 0.0569 | 3.81 | 3.51 |
| 22 | 64.6 | 0.526 | 0.125 | 0.349 | 0.0883 | 3.26 | 3.70 |
| 23 | 64.7 | 0.462 | 0.0446 | 0.493 | 0.180 | 2.36 | 3.47 |

## h. Anomalies

- layer 0 alone costs 0.464 nats, 9.30 times the median layer
