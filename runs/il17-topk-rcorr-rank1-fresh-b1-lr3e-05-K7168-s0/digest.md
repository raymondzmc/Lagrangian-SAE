# Digest: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s0

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K7168-s0
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- still improving at the end: no (validation_kl changes by -0.46% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.287 against train_kl_window_mean 0.293 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.292 | 0.292 [-0.0%] | - | 0.261 [+12.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.291 | 0.284 [+2.5%] | - | 0.246 [+18.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.291 | 0.284 [+2.5%] | - | 0.246 [+18.4%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7091 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 950: spike: one training batch at 0.753 nats against a mean of 0.372 before it
- step 1500: spike: one training batch at 0.772 nats against a mean of 0.358 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: spike: one training batch at 0.906 nats against a mean of 0.291 before it
- step 4600: best validation_kl on the probe batch: 0.281 nats
- step 5000: kept set never stops changing (final rate 0.211 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.15 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.899 | 1.21 | 7170 | 1.00 | 0.0894 | 0.000489 |
| 20 | 0.800 | 0.907 | 7170 | 1.00 | 0.245 | 0.00126 |
| 40 | 0.586 | 0.639 | 7170 | 1.00 | 0.545 | 0.00233 |
| 60 | 0.515 | 0.532 | 7170 | 1.00 | 0.810 | 0.00319 |
| 120 | 0.438 | 0.472 | 7170 | 1.00 | 1.64 | 0.00462 |
| 220 | 0.408 | 0.433 | 7170 | 1.00 | 2.74 | 0.00588 |
| 420 | 0.377 | 0.386 | 7170 | 1.00 | 4.23 | 0.00723 |
| 800 | 0.346 | 0.374 | 7170 | 1.00 | 6.23 | 0.00879 |
| 1450 | 0.336 | 0.358 | 7170 | 1.00 | 8.50 | 0.0103 |
| 2700 | 0.308 | 0.319 | 7170 | 1.00 | 10.6 | 0.0117 |
| 5000 | 0.291 | 0.294 | 7170 | 1.00 | 11.1 | 0.0120 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.633 | 0.124 | 0.244 | 0.0369 | 1.04 | 0.991 |
| 1 | 256 | 0.495 | 0.134 | 0.371 | 0.0342 | 1.71 | 1.60 |
| 2 | 256 | 0.620 | 0.146 | 0.234 | 0.0408 | 2.05 | 1.75 |
| 3 | 256 | 0.554 | 0.109 | 0.337 | 0.0468 | 2.04 | 1.79 |
| 4 | 256 | 0.670 | 0.122 | 0.208 | 0.0408 | 2.04 | 1.81 |
| 5 | 256 | 0.728 | 0.116 | 0.156 | 0.0429 | 1.99 | 1.81 |
| 6 | 256 | 0.756 | 0.112 | 0.131 | 0.0376 | 2.07 | 1.86 |
| 7 | 256 | 0.737 | 0.113 | 0.150 | 0.0303 | 2.08 | 1.90 |
| 8 | 256 | 0.756 | 0.107 | 0.137 | 0.0260 | 2.12 | 1.92 |
| 9 | 256 | 0.718 | 0.0931 | 0.189 | 0.0242 | 2.08 | 1.95 |
| 10 | 256 | 0.642 | 0.0687 | 0.289 | 0.0225 | 2.08 | 1.97 |
| 11 | 256 | 0.753 | 0.0748 | 0.172 | 0.0177 | 2.10 | 1.98 |
| 12 | 256 | 0.778 | 0.0763 | 0.146 | 0.0176 | 2.12 | 2.00 |
| 13 | 256 | 0.781 | 0.0734 | 0.145 | 0.0126 | 2.15 | 2.01 |
| 14 | 256 | 0.804 | 0.0656 | 0.130 | 0.0119 | 2.12 | 2.05 |
| 15 | 256 | 0.766 | 0.0600 | 0.174 | 0.0128 | 2.16 | 2.11 |
| 16 | 256 | 0.829 | 0.0363 | 0.135 | 0.0162 | 2.20 | 2.15 |
| 17 | 256 | 0.766 | 0.0278 | 0.207 | 0.00898 | 2.22 | 2.13 |
| 18 | 256 | 0.776 | 0.0232 | 0.201 | 0.00956 | 2.20 | 2.14 |
| 19 | 256 | 0.786 | 0.0154 | 0.199 | 0.0103 | 2.20 | 2.15 |
| 20 | 256 | 0.728 | 0.0115 | 0.260 | 0.00722 | 2.23 | 2.22 |
| 21 | 256 | 0.729 | 0.00855 | 0.262 | 0.00516 | 2.26 | 2.21 |
| 22 | 256 | 0.690 | 0.00694 | 0.303 | 0.00426 | 2.27 | 2.23 |
| 23 | 256 | 0.693 | 0.00641 | 0.300 | 0.00426 | 2.32 | 2.24 |
| 24 | 256 | 0.616 | 0.00452 | 0.379 | 0.00573 | 2.29 | 2.24 |
| 25 | 256 | 0.627 | 0.00383 | 0.369 | 0.0108 | 2.31 | 2.26 |
| 26 | 256 | 0.516 | 0.00312 | 0.481 | 0.0141 | 2.21 | 2.25 |
| 27 | 256 | 0.419 | 0.000973 | 0.580 | 0.0127 | 1.66 | 2.15 |

## h. Anomalies

- none flagged
