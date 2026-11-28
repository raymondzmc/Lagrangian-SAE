# Digest: il06-joint-halfbatch-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-halfbatch-fresh-b1-K1792-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each update is two batches of 4 contexts whose gradients are added, the count's penalty applied to each half, in place of one batch of 8
- config diff from the parent:
  - data.batch_contexts: 8 -> 4
  - optim.accumulate: 1 -> 2
  - trainable.calibration_batches: 16 -> 32

## b. Hypothesis and predictions

**Hypothesis**

The brief asks whether Qwen3-1.7B's half batches matter before a result there is trusted. This is that set-up on Qwen3-0.6B, where the full batch also fits: the old joint arm, the same contexts an update.

**Predictions**

- within 4.3% of the full-batch run (0.3807): the half batches do not matter
- more than 4.3% above it: every 1.7B comparison carries that handicap for the arms with a count penalty, and the baseline does not
- the count ends within 1% of K

## c. Health flags

- reached the count: yes (active_count 1783 against K 1792, -0.5%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.42% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.381 against train_kl_window_mean 0.382 over the last 10% of steps (-0.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.383 | 0.430 [-11.0%] | - | 0.381 [+0.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.375 | 0.422 [-11.3%] | - | 0.375 [-0.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.374 | 0.422 [-11.4%] | - | 0.379 [-1.3%] |
| active_count, final step (neurons per token; nearer K is better) | 1783 | 1792 | - | 1786 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 1.80 nats against a mean of 0.630 before it
- step 1000: spike: one training batch at 1.91 nats against a mean of 0.573 before it
- step 1800: selection numbers at 90% of their final movement
- step 1900: output_share_from_bypass at 90% of its final value
- step 1900: spike: one training batch at 1.60 nats against a mean of 0.523 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 4650: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.372 nats
- step 5000: multiplier within 1% of its final value (0.0700) from here on
- step 5000: kept set never stops changing (final rate 0.231 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.41 | - | 2260 | - | 0 | 0.200 | 0 | 0 |
| 10 | 3.71 | 3.80 | 4920 | 1.91 | 0.00523 | 0.176 | 0.166 | 0.00416 |
| 20 | 2.13 | 2.41 | 4100 | 3.22 | 0.0207 | 0.202 | 0.398 | 0.00913 |
| 40 | 1.15 | 1.27 | 3040 | 4.75 | 0.0983 | 0.253 | 0.844 | 0.0166 |
| 60 | 0.981 | 1.01 | 2190 | 5.17 | 0.226 | 0.297 | 1.20 | 0.0202 |
| 120 | 0.856 | 0.878 | 1730 | 4.81 | 0.419 | 0.332 | 2.55 | 0.0278 |
| 220 | 0.717 | 0.723 | 1640 | 3.94 | 0.472 | 0.348 | 3.84 | 0.0314 |
| 420 | 0.662 | 0.653 | 1730 | 2.78 | 0.575 | 0.375 | 6.79 | 0.0383 |
| 800 | 0.541 | 0.565 | 1720 | 0.850 | 0.686 | 0.392 | 8.85 | 0.0431 |
| 1450 | 0.526 | 0.555 | 1740 | 0.283 | 0.863 | 0.406 | 12.4 | 0.0530 |
| 2700 | 0.443 | 0.457 | 1780 | 0.197 | 0.982 | 0.414 | 15.1 | 0.0595 |
| 5000 | 0.374 | 0.384 | 1780 | 0.0700 | 1.01 | 0.416 | 16.1 | 0.0625 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 49.4 | 0.471 | 0.317 | 0.212 | 0.0990 | 0.421 | 2.27 | 1.79 |
| 1 | 33.1 | 0.412 | 0.294 | 0.294 | 0.111 | 0.757 | 2.47 | 2.00 |
| 2 | 27.9 | 0.426 | 0.307 | 0.267 | 0.0830 | 0.723 | 2.72 | 2.28 |
| 3 | 25.7 | 0.513 | 0.252 | 0.235 | 0.0722 | 0.805 | 2.89 | 2.35 |
| 4 | 28.5 | 0.587 | 0.246 | 0.167 | 0.0681 | 0.830 | 2.94 | 2.37 |
| 5 | 35.8 | 0.583 | 0.249 | 0.168 | 0.0631 | 0.729 | 2.92 | 2.30 |
| 6 | 37.2 | 0.640 | 0.242 | 0.118 | 0.0596 | 0.749 | 3.06 | 2.35 |
| 7 | 32.0 | 0.614 | 0.237 | 0.149 | 0.0449 | 0.745 | 3.00 | 2.40 |
| 8 | 32.5 | 0.617 | 0.234 | 0.149 | 0.0399 | 0.691 | 2.94 | 2.37 |
| 9 | 32.5 | 0.590 | 0.219 | 0.191 | 0.0386 | 0.667 | 2.86 | 2.46 |
| 10 | 37.8 | 0.533 | 0.200 | 0.267 | 0.0372 | 0.715 | 2.69 | 2.58 |
| 11 | 34.8 | 0.566 | 0.229 | 0.205 | 0.0341 | 0.715 | 2.80 | 2.62 |
| 12 | 33.2 | 0.567 | 0.227 | 0.206 | 0.0310 | 0.705 | 2.79 | 2.62 |
| 13 | 32.2 | 0.582 | 0.220 | 0.199 | 0.0267 | 0.732 | 2.79 | 2.69 |
| 14 | 40.9 | 0.605 | 0.202 | 0.193 | 0.0291 | 0.769 | 2.91 | 2.73 |
| 15 | 44.1 | 0.567 | 0.188 | 0.245 | 0.0337 | 0.781 | 2.94 | 2.92 |
| 16 | 102 | 0.705 | 0.122 | 0.173 | 0.0378 | 0.816 | 3.03 | 3.01 |
| 17 | 67.8 | 0.694 | 0.108 | 0.198 | 0.0304 | 0.938 | 3.22 | 3.07 |
| 18 | 83.7 | 0.696 | 0.105 | 0.198 | 0.0304 | 1.09 | 3.38 | 3.38 |
| 19 | 116 | 0.709 | 0.0811 | 0.210 | 0.0329 | 1.14 | 3.36 | 3.60 |
| 20 | 107 | 0.679 | 0.0700 | 0.251 | 0.0266 | 1.32 | 3.49 | 3.69 |
| 21 | 115 | 0.669 | 0.0484 | 0.283 | 0.0221 | 1.72 | 3.42 | 3.72 |
| 22 | 89.6 | 0.628 | 0.0437 | 0.328 | 0.0172 | 2.17 | 3.46 | 3.70 |
| 23 | 84.5 | 0.642 | 0.0406 | 0.317 | 0.0155 | 2.65 | 3.53 | 3.66 |
| 24 | 90.5 | 0.585 | 0.0333 | 0.382 | 0.0146 | 2.78 | 3.48 | 3.72 |
| 25 | 110 | 0.602 | 0.0332 | 0.365 | 0.0145 | 2.64 | 3.53 | 3.84 |
| 26 | 148 | 0.619 | 0.0280 | 0.353 | 0.0209 | 2.34 | 3.38 | 3.99 |
| 27 | 111 | 0.430 | 0.0112 | 0.559 | 0.0293 | 2.72 | 2.44 | 4.05 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.497
