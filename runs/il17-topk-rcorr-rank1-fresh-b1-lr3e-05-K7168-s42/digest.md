# Digest: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s42

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.81% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.290 against train_kl_window_mean 0.303 over the last 10% of steps (-4.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.301 | 0.295 [+2.1%] | - | 0.258 [+16.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.282 | 0.273 [+3.3%] | - | 0.248 [+13.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.282 | 0.273 [+3.3%] | - | 0.249 [+13.5%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7043 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1300: spike: one training batch at 0.873 nats against a mean of 0.367 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.777 nats against a mean of 0.359 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.687 nats against a mean of 0.334 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.282 nats
- step 5000: kept set never stops changing (final rate 0.207 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.17 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.902 | 1.15 | 7170 | 1.00 | 0.0955 | 0.000536 |
| 20 | 0.795 | 0.854 | 7170 | 1.00 | 0.257 | 0.00132 |
| 40 | 0.577 | 0.647 | 7170 | 1.00 | 0.559 | 0.00246 |
| 60 | 0.499 | 0.561 | 7170 | 1.00 | 0.868 | 0.00336 |
| 120 | 0.427 | 0.437 | 7170 | 1.00 | 1.81 | 0.00496 |
| 220 | 0.393 | 0.420 | 7170 | 1.00 | 3.00 | 0.00626 |
| 420 | 0.377 | 0.390 | 7170 | 1.00 | 4.55 | 0.00764 |
| 800 | 0.348 | 0.381 | 7170 | 1.00 | 6.66 | 0.00925 |
| 1450 | 0.363 | 0.376 | 7170 | 1.00 | 9.03 | 0.0110 |
| 2700 | 0.323 | 0.332 | 7170 | 1.00 | 11.1 | 0.0122 |
| 5000 | 0.282 | 0.301 | 7170 | 1.00 | 11.6 | 0.0125 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.600 | 0.172 | 0.228 | 0.0538 | 1.83 | 1.74 |
| 1 | 256 | 0.510 | 0.142 | 0.348 | 0.0374 | 2.08 | 1.90 |
| 2 | 256 | 0.765 | 0.0959 | 0.139 | 0.0401 | 2.17 | 1.92 |
| 3 | 256 | 0.554 | 0.114 | 0.332 | 0.0455 | 2.18 | 1.95 |
| 4 | 256 | 0.666 | 0.130 | 0.204 | 0.0429 | 2.16 | 1.97 |
| 5 | 256 | 0.725 | 0.121 | 0.155 | 0.0449 | 2.13 | 1.96 |
| 6 | 256 | 0.755 | 0.117 | 0.128 | 0.0358 | 2.18 | 1.99 |
| 7 | 256 | 0.736 | 0.116 | 0.148 | 0.0309 | 2.18 | 2.01 |
| 8 | 256 | 0.756 | 0.109 | 0.135 | 0.0259 | 2.22 | 2.02 |
| 9 | 256 | 0.719 | 0.0945 | 0.187 | 0.0235 | 2.17 | 2.04 |
| 10 | 256 | 0.646 | 0.0699 | 0.284 | 0.0220 | 2.19 | 2.07 |
| 11 | 256 | 0.756 | 0.0755 | 0.169 | 0.0171 | 2.22 | 2.08 |
| 12 | 256 | 0.780 | 0.0756 | 0.145 | 0.0184 | 2.24 | 2.10 |
| 13 | 256 | 0.782 | 0.0746 | 0.143 | 0.0125 | 2.26 | 2.12 |
| 14 | 256 | 0.804 | 0.0664 | 0.129 | 0.0119 | 2.26 | 2.15 |
| 15 | 256 | 0.768 | 0.0604 | 0.172 | 0.0129 | 2.27 | 2.20 |
| 16 | 256 | 0.827 | 0.0371 | 0.136 | 0.0165 | 2.26 | 2.25 |
| 17 | 256 | 0.766 | 0.0291 | 0.205 | 0.00906 | 2.30 | 2.25 |
| 18 | 256 | 0.775 | 0.0248 | 0.200 | 0.00962 | 2.28 | 2.27 |
| 19 | 256 | 0.788 | 0.0165 | 0.196 | 0.0104 | 2.26 | 2.28 |
| 20 | 256 | 0.729 | 0.0119 | 0.259 | 0.00726 | 2.26 | 2.29 |
| 21 | 256 | 0.729 | 0.00907 | 0.262 | 0.00577 | 2.28 | 2.28 |
| 22 | 256 | 0.691 | 0.00714 | 0.302 | 0.00409 | 2.28 | 2.26 |
| 23 | 256 | 0.696 | 0.00658 | 0.298 | 0.00377 | 2.33 | 2.26 |
| 24 | 256 | 0.620 | 0.00464 | 0.375 | 0.00613 | 2.31 | 2.26 |
| 25 | 256 | 0.627 | 0.00389 | 0.369 | 0.0108 | 2.33 | 2.28 |
| 26 | 256 | 0.514 | 0.00312 | 0.483 | 0.0145 | 2.22 | 2.27 |
| 27 | 256 | 0.419 | 0.000978 | 0.580 | 0.0135 | 1.67 | 2.15 |

## h. Anomalies

- none flagged
