# Digest: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s1

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s1
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - optim.clip: (absent) -> torch
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.correction: recon_skip -> recon_skip_rank1
  - trainable.loss: (absent) -> kl
  - trainable.slice_gradients: (absent) -> False
  - trainable.student_devices: (absent) -> 1

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.11% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.292 against train_kl_window_mean 0.299 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.294 | 0.297 [-1.0%] | - | 0.259 [+13.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.288 | 0.299 [-3.8%] | - | 0.256 [+12.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.288 | 0.299 [-3.8%] | - | 0.246 [+16.9%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7057 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1800: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 0.798 nats against a mean of 0.338 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 2700: spike: one training batch at 0.779 nats against a mean of 0.343 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: best validation_kl on the probe batch: 0.288 nats
- step 4850: spike: one training batch at 0.960 nats against a mean of 0.295 before it
- step 5000: kept set never stops changing (final rate 0.210 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.16 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.907 | 1.32 | 7170 | 1.00 | 0.0806 | 0.000427 |
| 20 | 0.807 | 0.882 | 7170 | 1.00 | 0.223 | 0.00112 |
| 40 | 0.568 | 0.667 | 7170 | 1.00 | 0.473 | 0.00213 |
| 60 | 0.499 | 0.551 | 7170 | 1.00 | 0.726 | 0.00297 |
| 120 | 0.435 | 0.440 | 7170 | 1.00 | 1.53 | 0.00446 |
| 220 | 0.397 | 0.418 | 7170 | 1.00 | 2.58 | 0.00573 |
| 420 | 0.365 | 0.372 | 7170 | 1.00 | 4.08 | 0.00706 |
| 800 | 0.370 | 0.367 | 7170 | 1.00 | 6.14 | 0.00863 |
| 1450 | 0.342 | 0.352 | 7170 | 1.00 | 8.41 | 0.0102 |
| 2700 | 0.322 | 0.334 | 7170 | 1.00 | 10.5 | 0.0116 |
| 5000 | 0.288 | 0.296 | 7170 | 1.00 | 11.1 | 0.0120 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.598 | 0.172 | 0.230 | 0.0429 | 1.81 | 1.67 |
| 1 | 256 | 0.499 | 0.131 | 0.370 | 0.0309 | 1.82 | 1.62 |
| 2 | 256 | 0.629 | 0.143 | 0.228 | 0.0398 | 2.03 | 1.74 |
| 3 | 256 | 0.552 | 0.110 | 0.337 | 0.0445 | 2.01 | 1.77 |
| 4 | 256 | 0.668 | 0.123 | 0.210 | 0.0425 | 2.05 | 1.77 |
| 5 | 256 | 0.727 | 0.116 | 0.157 | 0.0442 | 1.97 | 1.78 |
| 6 | 256 | 0.752 | 0.114 | 0.134 | 0.0379 | 2.06 | 1.82 |
| 7 | 256 | 0.738 | 0.112 | 0.150 | 0.0312 | 2.04 | 1.86 |
| 8 | 256 | 0.754 | 0.107 | 0.138 | 0.0266 | 2.09 | 1.86 |
| 9 | 256 | 0.717 | 0.0925 | 0.191 | 0.0236 | 2.04 | 1.89 |
| 10 | 256 | 0.643 | 0.0694 | 0.288 | 0.0218 | 2.05 | 1.92 |
| 11 | 256 | 0.758 | 0.0736 | 0.169 | 0.0172 | 2.07 | 1.93 |
| 12 | 256 | 0.782 | 0.0738 | 0.144 | 0.0183 | 2.09 | 1.95 |
| 13 | 256 | 0.784 | 0.0731 | 0.143 | 0.0127 | 2.12 | 1.97 |
| 14 | 256 | 0.805 | 0.0653 | 0.129 | 0.0119 | 2.12 | 1.99 |
| 15 | 256 | 0.769 | 0.0594 | 0.171 | 0.0129 | 2.13 | 2.04 |
| 16 | 256 | 0.828 | 0.0362 | 0.136 | 0.0164 | 2.15 | 2.09 |
| 17 | 256 | 0.768 | 0.0279 | 0.204 | 0.00893 | 2.21 | 2.07 |
| 18 | 256 | 0.778 | 0.0235 | 0.198 | 0.00944 | 2.20 | 2.11 |
| 19 | 256 | 0.786 | 0.0154 | 0.198 | 0.0104 | 2.18 | 2.12 |
| 20 | 256 | 0.729 | 0.0112 | 0.259 | 0.00732 | 2.21 | 2.13 |
| 21 | 256 | 0.726 | 0.00842 | 0.265 | 0.00511 | 2.23 | 2.13 |
| 22 | 256 | 0.685 | 0.00672 | 0.308 | 0.00409 | 2.24 | 2.14 |
| 23 | 256 | 0.695 | 0.00622 | 0.299 | 0.00397 | 2.28 | 2.14 |
| 24 | 256 | 0.615 | 0.00434 | 0.380 | 0.00600 | 2.25 | 2.14 |
| 25 | 256 | 0.629 | 0.00364 | 0.367 | 0.0111 | 2.27 | 2.16 |
| 26 | 256 | 0.516 | 0.00294 | 0.482 | 0.0140 | 2.16 | 2.16 |
| 27 | 256 | 0.418 | 0.000931 | 0.581 | 0.0127 | 1.56 | 2.04 |

## h. Anomalies

- none flagged
