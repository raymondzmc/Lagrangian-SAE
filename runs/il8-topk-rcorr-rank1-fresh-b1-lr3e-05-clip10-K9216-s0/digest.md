# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K9216-s0

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K9216-s0
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 9216 against K 9216, +0.0%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.87% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.452 against train_kl_window_mean 0.495 over the last 10% of steps (-8.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.491 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.445 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.445 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9216 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1150: output_share_from_bypass at 90% of its final value
- step 2000: bypass matrix at 90% of its final norm
- step 2050: re-mixing matrix at 90% of its final change
- step 2450: spike: one training batch at 1.85 nats against a mean of 0.660 before it
- step 3650: spike: one training batch at 1.97 nats against a mean of 0.565 before it
- step 4350: spike: one training batch at 1.47 nats against a mean of 0.497 before it
- step 4650: best validation_kl on the probe batch: 0.445 nats
- step 5000: kept set never stops changing (final rate 0.275 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.06 | - | 9220 | 1.00 | 0 | 0 |
| 10 | 1.70 | 3.32 | 9220 | 1.00 | 0.202 | 0.00344 |
| 20 | 0.846 | 1.21 | 9220 | 1.00 | 0.523 | 0.00774 |
| 40 | 0.631 | 0.782 | 9220 | 1.00 | 1.29 | 0.0128 |
| 60 | 0.607 | 0.690 | 9220 | 1.00 | 2.16 | 0.0161 |
| 120 | 0.665 | 0.741 | 9220 | 1.00 | 5.26 | 0.0241 |
| 220 | 0.646 | 0.780 | 9220 | 1.00 | 8.52 | 0.0292 |
| 420 | 0.649 | 0.745 | 9220 | 1.00 | 12.4 | 0.0349 |
| 800 | 0.646 | 0.734 | 9220 | 1.00 | 17.3 | 0.0407 |
| 1450 | 0.640 | 0.718 | 9220 | 1.00 | 22.3 | 0.0453 |
| 2700 | 0.558 | 0.626 | 9220 | 1.00 | 26.8 | 0.0493 |
| 5000 | 0.445 | 0.499 | 9220 | 1.00 | 27.8 | 0.0487 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.319 | 0.432 | 0.249 | 0.124 | 4.70 | 4.50 |
| 1 | 256 | 0.351 | 0.422 | 0.227 | 0.0351 | 4.56 | 3.81 |
| 2 | 256 | 0.485 | 0.357 | 0.158 | 0.0334 | 4.38 | 3.64 |
| 3 | 256 | 0.544 | 0.307 | 0.149 | 0.0336 | 4.50 | 3.70 |
| 4 | 256 | 0.453 | 0.250 | 0.297 | 0.0271 | 4.66 | 3.82 |
| 5 | 256 | 0.517 | 0.208 | 0.275 | 0.0245 | 4.63 | 3.92 |
| 6 | 256 | 0.567 | 0.203 | 0.230 | 0.0328 | 4.50 | 3.96 |
| 7 | 256 | 0.625 | 0.227 | 0.147 | 0.0236 | 4.55 | 4.01 |
| 8 | 256 | 0.670 | 0.207 | 0.123 | 0.0266 | 4.54 | 4.05 |
| 9 | 256 | 0.654 | 0.209 | 0.137 | 0.0274 | 4.57 | 4.05 |
| 10 | 256 | 0.639 | 0.210 | 0.151 | 0.0300 | 4.54 | 4.04 |
| 11 | 256 | 0.632 | 0.212 | 0.156 | 0.0263 | 4.53 | 4.04 |
| 12 | 256 | 0.640 | 0.199 | 0.160 | 0.0250 | 4.56 | 4.05 |
| 13 | 256 | 0.658 | 0.209 | 0.133 | 0.0245 | 4.66 | 4.03 |
| 14 | 256 | 0.655 | 0.216 | 0.129 | 0.0251 | 4.68 | 4.05 |
| 15 | 256 | 0.681 | 0.215 | 0.104 | 0.0207 | 4.73 | 4.06 |
| 16 | 256 | 0.626 | 0.197 | 0.178 | 0.0198 | 4.74 | 4.09 |
| 17 | 256 | 0.664 | 0.210 | 0.126 | 0.0186 | 4.70 | 4.12 |
| 18 | 256 | 0.700 | 0.205 | 0.0953 | 0.0205 | 4.57 | 4.15 |
| 19 | 256 | 0.673 | 0.165 | 0.162 | 0.0151 | 4.60 | 4.18 |
| 20 | 256 | 0.720 | 0.169 | 0.110 | 0.0156 | 4.72 | 4.21 |
| 21 | 256 | 0.769 | 0.158 | 0.0730 | 0.0161 | 4.69 | 4.25 |
| 22 | 256 | 0.761 | 0.123 | 0.116 | 0.0175 | 4.66 | 4.32 |
| 23 | 256 | 0.742 | 0.0963 | 0.162 | 0.0186 | 4.68 | 4.38 |
| 24 | 256 | 0.715 | 0.0760 | 0.208 | 0.0143 | 4.68 | 4.41 |
| 25 | 256 | 0.766 | 0.0705 | 0.163 | 0.0134 | 4.73 | 4.41 |
| 26 | 256 | 0.751 | 0.0616 | 0.188 | 0.0117 | 4.77 | 4.43 |
| 27 | 256 | 0.766 | 0.0535 | 0.181 | 0.0103 | 4.79 | 4.44 |
| 28 | 256 | 0.755 | 0.0409 | 0.204 | 0.0139 | 4.79 | 4.46 |
| 29 | 256 | 0.717 | 0.0338 | 0.249 | 0.0111 | 4.80 | 4.47 |
| 30 | 256 | 0.681 | 0.0275 | 0.291 | 0.0106 | 4.83 | 4.48 |
| 31 | 256 | 0.690 | 0.0235 | 0.287 | 0.0127 | 4.85 | 4.51 |
| 32 | 256 | 0.728 | 0.0227 | 0.249 | 0.0178 | 4.87 | 4.55 |
| 33 | 256 | 0.667 | 0.0186 | 0.315 | 0.0145 | 4.78 | 4.57 |
| 34 | 256 | 0.420 | 0.0121 | 0.568 | 0.0365 | 4.58 | 4.51 |
| 35 | 256 | 0.643 | 0.00530 | 0.352 | 0.0328 | 3.52 | 4.31 |

## h. Anomalies

- layer 0 alone costs 0.124 nats, 5.98 times the median layer
- the probe took 1050 of 3710 seconds, over the 10% allowed
