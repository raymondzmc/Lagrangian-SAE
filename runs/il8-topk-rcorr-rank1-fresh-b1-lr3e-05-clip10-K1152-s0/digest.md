# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s0

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s0
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 1152 against K 1152, +0.0%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.35% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.811 against train_kl_window_mean 0.881 over the last 10% of steps (-7.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.878 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.788 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.788 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1152 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 850: spike: one training batch at 3.32 nats against a mean of 1.27 before it
- step 1300: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 2.59 nats against a mean of 1.02 before it
- step 4200: spike: one training batch at 3.29 nats against a mean of 0.895 before it
- step 5000: best validation_kl on the probe batch: 0.788 nats
- step 5000: kept set never stops changing (final rate 0.357 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.24 | - | 1150 | 1.00 | 0 | 0 |
| 10 | 5.76 | 5.94 | 1150 | 1.00 | 0.169 | 0.00402 |
| 20 | 5.33 | 5.51 | 1150 | 1.00 | 0.445 | 0.00951 |
| 40 | 2.31 | 2.55 | 1150 | 1.00 | 1.25 | 0.0209 |
| 60 | 1.63 | 1.72 | 1150 | 1.00 | 2.18 | 0.0280 |
| 120 | 1.45 | 1.56 | 1150 | 1.00 | 6.03 | 0.0382 |
| 220 | 1.50 | 1.56 | 1150 | 1.00 | 9.54 | 0.0437 |
| 420 | 1.27 | 1.36 | 1150 | 1.00 | 13.5 | 0.0496 |
| 800 | 1.25 | 1.27 | 1150 | 1.00 | 18.1 | 0.0550 |
| 1450 | 1.08 | 1.20 | 1150 | 1.00 | 23.2 | 0.0644 |
| 2700 | 0.914 | 1.00 | 1150 | 1.00 | 27.8 | 0.0688 |
| 5000 | 0.788 | 0.879 | 1150 | 1.00 | 29.1 | 0.0696 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.308 | 0.414 | 0.278 | 0.158 | 4.02 | 4.00 |
| 1 | 32.0 | 0.344 | 0.445 | 0.210 | 0.0336 | 4.09 | 3.47 |
| 2 | 32.0 | 0.443 | 0.408 | 0.149 | 0.0336 | 4.37 | 3.50 |
| 3 | 32.0 | 0.520 | 0.345 | 0.135 | 0.0377 | 4.53 | 3.60 |
| 4 | 32.0 | 0.437 | 0.289 | 0.274 | 0.0424 | 4.63 | 3.78 |
| 5 | 32.0 | 0.498 | 0.255 | 0.247 | 0.0397 | 4.77 | 3.89 |
| 6 | 32.0 | 0.661 | 0.182 | 0.157 | 0.0701 | 4.60 | 3.92 |
| 7 | 32.0 | 0.602 | 0.264 | 0.134 | 0.0372 | 4.70 | 4.02 |
| 8 | 32.0 | 0.647 | 0.239 | 0.115 | 0.0389 | 4.74 | 4.05 |
| 9 | 32.0 | 0.629 | 0.237 | 0.134 | 0.0331 | 4.76 | 4.08 |
| 10 | 32.0 | 0.620 | 0.232 | 0.148 | 0.0400 | 4.77 | 4.09 |
| 11 | 32.0 | 0.606 | 0.237 | 0.157 | 0.0402 | 4.80 | 4.08 |
| 12 | 32.0 | 0.612 | 0.222 | 0.166 | 0.0442 | 4.81 | 4.10 |
| 13 | 32.0 | 0.617 | 0.239 | 0.144 | 0.0342 | 4.89 | 4.09 |
| 14 | 32.0 | 0.621 | 0.242 | 0.136 | 0.0355 | 4.92 | 4.11 |
| 15 | 32.0 | 0.630 | 0.254 | 0.116 | 0.0301 | 4.96 | 4.11 |
| 16 | 32.0 | 0.599 | 0.218 | 0.183 | 0.0274 | 4.86 | 4.13 |
| 17 | 32.0 | 0.607 | 0.250 | 0.143 | 0.0283 | 4.92 | 4.15 |
| 18 | 32.0 | 0.643 | 0.245 | 0.111 | 0.0268 | 4.84 | 4.17 |
| 19 | 32.0 | 0.608 | 0.206 | 0.186 | 0.0262 | 4.83 | 4.19 |
| 20 | 32.0 | 0.667 | 0.208 | 0.125 | 0.0227 | 4.98 | 4.22 |
| 21 | 32.0 | 0.720 | 0.195 | 0.0854 | 0.0267 | 4.95 | 4.27 |
| 22 | 32.0 | 0.719 | 0.148 | 0.133 | 0.0327 | 4.97 | 4.37 |
| 23 | 32.0 | 0.704 | 0.116 | 0.180 | 0.0333 | 5.07 | 4.48 |
| 24 | 32.0 | 0.666 | 0.0951 | 0.239 | 0.0279 | 5.05 | 4.58 |
| 25 | 32.0 | 0.717 | 0.0923 | 0.191 | 0.0243 | 5.13 | 4.66 |
| 26 | 32.0 | 0.694 | 0.0842 | 0.222 | 0.0237 | 5.20 | 4.73 |
| 27 | 32.0 | 0.699 | 0.0784 | 0.223 | 0.0269 | 5.24 | 4.81 |
| 28 | 32.0 | 0.677 | 0.0671 | 0.256 | 0.0300 | 5.26 | 4.89 |
| 29 | 32.0 | 0.637 | 0.0573 | 0.306 | 0.0278 | 5.28 | 4.95 |
| 30 | 32.0 | 0.585 | 0.0491 | 0.366 | 0.0280 | 5.30 | 5.00 |
| 31 | 32.0 | 0.583 | 0.0453 | 0.372 | 0.0422 | 5.30 | 5.05 |
| 32 | 32.0 | 0.626 | 0.0444 | 0.330 | 0.0360 | 5.34 | 5.16 |
| 33 | 32.0 | 0.551 | 0.0357 | 0.413 | 0.0364 | 5.04 | 5.20 |
| 34 | 32.0 | 0.304 | 0.0198 | 0.676 | 0.0849 | 4.73 | 5.18 |
| 35 | 32.0 | 0.544 | 0.00842 | 0.447 | 0.139 | 3.25 | 4.94 |

## h. Anomalies

- the probe took 1060 of 3730 seconds, over the 10% allowed
