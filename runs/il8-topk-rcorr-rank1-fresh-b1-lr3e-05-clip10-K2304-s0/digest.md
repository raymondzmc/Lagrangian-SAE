# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s0

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s0
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.699 against train_kl_window_mean 0.735 over the last 10% of steps (-5.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.735 | - | - | 0.648 [+13.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.693 | - | - | 0.605 [+14.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.693 | - | - | 0.609 [+13.9%] |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | 2283 |
| trained numbers (count) | 1209286656 | - | - | 1208549376 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1350: output_share_from_bypass at 90% of its final value
- step 1450: spike: one training batch at 2.96 nats against a mean of 1.06 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 3550: spike: one training batch at 2.65 nats against a mean of 0.790 before it
- step 4200: spike: one training batch at 2.20 nats against a mean of 0.758 before it
- step 4900: best validation_kl on the probe batch: 0.688 nats
- step 5000: kept set never stops changing (final rate 0.334 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.91 | - | 2300 | 1.00 | 0 | 0 |
| 10 | 5.30 | 5.58 | 2300 | 1.00 | 0.175 | 0.00399 |
| 20 | 2.88 | 4.24 | 2300 | 1.00 | 0.486 | 0.00893 |
| 40 | 1.28 | 1.42 | 2300 | 1.00 | 1.32 | 0.0184 |
| 60 | 1.06 | 1.20 | 2300 | 1.00 | 2.30 | 0.0222 |
| 120 | 1.06 | 1.24 | 2300 | 1.00 | 5.48 | 0.0318 |
| 220 | 1.12 | 1.26 | 2300 | 1.00 | 8.84 | 0.0370 |
| 420 | 0.991 | 1.12 | 2300 | 1.00 | 12.6 | 0.0421 |
| 800 | 1.03 | 1.06 | 2300 | 1.00 | 17.4 | 0.0477 |
| 1450 | 0.949 | 1.09 | 2300 | 1.00 | 22.6 | 0.0553 |
| 2700 | 0.785 | 0.851 | 2300 | 1.00 | 27.2 | 0.0595 |
| 5000 | 0.693 | 0.739 | 2300 | 1.00 | 28.4 | 0.0601 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.296 | 0.448 | 0.256 | 0.180 | 4.39 | 4.30 |
| 1 | 64.0 | 0.300 | 0.493 | 0.206 | 0.0394 | 4.30 | 3.64 |
| 2 | 64.0 | 0.455 | 0.401 | 0.144 | 0.0343 | 4.46 | 3.62 |
| 3 | 64.0 | 0.519 | 0.340 | 0.141 | 0.0361 | 4.52 | 3.66 |
| 4 | 64.0 | 0.428 | 0.284 | 0.288 | 0.0413 | 4.66 | 3.77 |
| 5 | 64.0 | 0.498 | 0.240 | 0.262 | 0.0328 | 4.70 | 3.88 |
| 6 | 64.0 | 0.644 | 0.181 | 0.175 | 0.0584 | 4.53 | 3.91 |
| 7 | 64.0 | 0.610 | 0.251 | 0.139 | 0.0294 | 4.59 | 3.99 |
| 8 | 64.0 | 0.653 | 0.228 | 0.119 | 0.0378 | 4.62 | 4.03 |
| 9 | 64.0 | 0.636 | 0.228 | 0.136 | 0.0324 | 4.63 | 4.04 |
| 10 | 64.0 | 0.627 | 0.223 | 0.150 | 0.0357 | 4.66 | 4.04 |
| 11 | 64.0 | 0.615 | 0.227 | 0.157 | 0.0344 | 4.66 | 4.03 |
| 12 | 64.0 | 0.620 | 0.214 | 0.165 | 0.0375 | 4.66 | 4.03 |
| 13 | 64.0 | 0.628 | 0.230 | 0.142 | 0.0333 | 4.76 | 4.03 |
| 14 | 64.0 | 0.634 | 0.233 | 0.134 | 0.0322 | 4.78 | 4.03 |
| 15 | 64.0 | 0.650 | 0.238 | 0.112 | 0.0274 | 4.82 | 4.04 |
| 16 | 64.0 | 0.607 | 0.212 | 0.181 | 0.0272 | 4.78 | 4.06 |
| 17 | 64.0 | 0.628 | 0.238 | 0.135 | 0.0238 | 4.78 | 4.09 |
| 18 | 64.0 | 0.661 | 0.235 | 0.104 | 0.0248 | 4.67 | 4.11 |
| 19 | 64.0 | 0.632 | 0.194 | 0.173 | 0.0224 | 4.68 | 4.15 |
| 20 | 64.0 | 0.691 | 0.193 | 0.116 | 0.0211 | 4.83 | 4.17 |
| 21 | 64.0 | 0.740 | 0.180 | 0.0794 | 0.0224 | 4.79 | 4.22 |
| 22 | 64.0 | 0.738 | 0.138 | 0.123 | 0.0287 | 4.80 | 4.31 |
| 23 | 64.0 | 0.723 | 0.107 | 0.170 | 0.0287 | 4.86 | 4.39 |
| 24 | 64.0 | 0.688 | 0.0868 | 0.225 | 0.0226 | 4.86 | 4.46 |
| 25 | 64.0 | 0.739 | 0.0825 | 0.179 | 0.0203 | 4.93 | 4.51 |
| 26 | 64.0 | 0.722 | 0.0725 | 0.205 | 0.0183 | 4.99 | 4.56 |
| 27 | 64.0 | 0.729 | 0.0667 | 0.204 | 0.0197 | 5.01 | 4.61 |
| 28 | 64.0 | 0.712 | 0.0548 | 0.234 | 0.0222 | 5.04 | 4.67 |
| 29 | 64.0 | 0.676 | 0.0455 | 0.279 | 0.0193 | 5.04 | 4.71 |
| 30 | 64.0 | 0.629 | 0.0383 | 0.332 | 0.0240 | 5.08 | 4.75 |
| 31 | 64.0 | 0.630 | 0.0346 | 0.336 | 0.0341 | 5.08 | 4.78 |
| 32 | 64.0 | 0.668 | 0.0345 | 0.298 | 0.0316 | 5.13 | 4.88 |
| 33 | 64.0 | 0.599 | 0.0280 | 0.373 | 0.0285 | 4.94 | 4.92 |
| 34 | 64.0 | 0.346 | 0.0163 | 0.638 | 0.0643 | 4.64 | 4.87 |
| 35 | 64.0 | 0.611 | 0.00648 | 0.383 | 0.0835 | 3.36 | 4.66 |

## h. Anomalies

- layer 0 alone costs 0.180 nats, 5.70 times the median layer
- the probe took 1060 of 3730 seconds, over the 10% allowed
