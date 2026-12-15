# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s42

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
- git commit: 9ad152ae29
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- still improving at the end: yes (validation_kl changes by -2.32% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.777 against train_kl_window_mean 0.886 over the last 10% of steps (-12.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.875 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.768 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.768 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1152 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 3.45 nats against a mean of 1.31 before it
- step 1400: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 2.64 nats against a mean of 1.14 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 3500: spike: one training batch at 2.12 nats against a mean of 0.940 before it
- step 4950: best validation_kl on the probe batch: 0.763 nats
- step 5000: kept set never stops changing (final rate 0.353 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.25 | - | 1150 | 1.00 | 0 | 0 |
| 10 | 5.80 | 5.72 | 1150 | 1.00 | 0.177 | 0.00423 |
| 20 | 5.41 | 5.54 | 1150 | 1.00 | 0.466 | 0.00983 |
| 40 | 2.36 | 2.91 | 1150 | 1.00 | 1.18 | 0.0197 |
| 60 | 1.62 | 2.01 | 1150 | 1.00 | 2.27 | 0.0259 |
| 120 | 1.45 | 1.57 | 1150 | 1.00 | 5.87 | 0.0379 |
| 220 | 1.34 | 1.51 | 1150 | 1.00 | 9.43 | 0.0432 |
| 420 | 1.23 | 1.34 | 1150 | 1.00 | 13.2 | 0.0491 |
| 800 | 1.15 | 1.26 | 1150 | 1.00 | 17.9 | 0.0569 |
| 1450 | 1.01 | 1.16 | 1150 | 1.00 | 23.0 | 0.0628 |
| 2700 | 0.923 | 1.05 | 1150 | 1.00 | 27.6 | 0.0683 |
| 5000 | 0.768 | 0.880 | 1150 | 1.00 | 28.9 | 0.0690 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.318 | 0.398 | 0.284 | 0.0923 | 3.88 | 3.89 |
| 1 | 32.0 | 0.350 | 0.427 | 0.223 | 0.0369 | 3.96 | 3.40 |
| 2 | 32.0 | 0.458 | 0.393 | 0.149 | 0.0287 | 4.16 | 3.47 |
| 3 | 32.0 | 0.517 | 0.346 | 0.137 | 0.0357 | 4.44 | 3.63 |
| 4 | 32.0 | 0.442 | 0.289 | 0.269 | 0.0410 | 4.63 | 3.80 |
| 5 | 32.0 | 0.504 | 0.250 | 0.246 | 0.0381 | 4.72 | 3.87 |
| 6 | 32.0 | 0.588 | 0.215 | 0.198 | 0.0678 | 4.54 | 3.90 |
| 7 | 32.0 | 0.609 | 0.260 | 0.130 | 0.0339 | 4.67 | 3.98 |
| 8 | 32.0 | 0.650 | 0.236 | 0.113 | 0.0413 | 4.69 | 4.02 |
| 9 | 32.0 | 0.628 | 0.236 | 0.135 | 0.0340 | 4.66 | 4.05 |
| 10 | 32.0 | 0.618 | 0.232 | 0.149 | 0.0397 | 4.75 | 4.05 |
| 11 | 32.0 | 0.603 | 0.238 | 0.160 | 0.0417 | 4.79 | 4.05 |
| 12 | 32.0 | 0.609 | 0.223 | 0.168 | 0.0412 | 4.79 | 4.06 |
| 13 | 32.0 | 0.608 | 0.244 | 0.148 | 0.0342 | 4.86 | 4.07 |
| 14 | 32.0 | 0.614 | 0.244 | 0.141 | 0.0359 | 4.90 | 4.07 |
| 15 | 32.0 | 0.628 | 0.254 | 0.118 | 0.0309 | 4.93 | 4.08 |
| 16 | 32.0 | 0.595 | 0.223 | 0.182 | 0.0276 | 4.85 | 4.10 |
| 17 | 32.0 | 0.607 | 0.250 | 0.143 | 0.0285 | 4.90 | 4.13 |
| 18 | 32.0 | 0.644 | 0.244 | 0.112 | 0.0284 | 4.81 | 4.14 |
| 19 | 32.0 | 0.611 | 0.204 | 0.185 | 0.0254 | 4.81 | 4.17 |
| 20 | 32.0 | 0.669 | 0.208 | 0.124 | 0.0233 | 4.95 | 4.20 |
| 21 | 32.0 | 0.717 | 0.195 | 0.0878 | 0.0272 | 4.92 | 4.24 |
| 22 | 32.0 | 0.722 | 0.147 | 0.131 | 0.0326 | 4.95 | 4.35 |
| 23 | 32.0 | 0.704 | 0.114 | 0.182 | 0.0339 | 5.04 | 4.45 |
| 24 | 32.0 | 0.668 | 0.0934 | 0.239 | 0.0279 | 5.04 | 4.56 |
| 25 | 32.0 | 0.717 | 0.0912 | 0.191 | 0.0243 | 5.12 | 4.63 |
| 26 | 32.0 | 0.695 | 0.0827 | 0.223 | 0.0242 | 5.19 | 4.70 |
| 27 | 32.0 | 0.702 | 0.0776 | 0.221 | 0.0261 | 5.21 | 4.78 |
| 28 | 32.0 | 0.677 | 0.0666 | 0.257 | 0.0291 | 5.23 | 4.87 |
| 29 | 32.0 | 0.639 | 0.0567 | 0.305 | 0.0286 | 5.25 | 4.92 |
| 30 | 32.0 | 0.587 | 0.0490 | 0.364 | 0.0290 | 5.28 | 4.96 |
| 31 | 32.0 | 0.586 | 0.0449 | 0.369 | 0.0408 | 5.28 | 5.01 |
| 32 | 32.0 | 0.625 | 0.0446 | 0.331 | 0.0358 | 5.34 | 5.13 |
| 33 | 32.0 | 0.551 | 0.0352 | 0.414 | 0.0362 | 5.02 | 5.18 |
| 34 | 32.0 | 0.301 | 0.0196 | 0.679 | 0.0844 | 4.70 | 5.15 |
| 35 | 32.0 | 0.532 | 0.00851 | 0.459 | 0.135 | 3.25 | 4.92 |

## h. Anomalies

- the probe took 1060 of 3730 seconds, over the 10% allowed
