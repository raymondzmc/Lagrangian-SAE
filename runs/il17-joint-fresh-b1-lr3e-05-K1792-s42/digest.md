# Digest: il17-joint-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il17-joint-fresh-b1-lr3e-05-K1792-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: thresholds in each neuron's own scale at rate 0.1 and kernel width 0.2 (the old joint arm) in place of the layer's cut-off at 0.005 and 0.5
- config diff from the parent:
  - optim.lr: 0.005 -> 0.1
  - trainable.mask.bandwidth: 0.5 -> 0.2
  - trainable.mask.units: layer_cut -> neuron

## b. Hypothesis and predictions

**Hypothesis**

Remove-one on Qwen3-1.7B, 64 a layer: the frozen form without its cut-off units. Seed 42.

**Predictions**

- above the frozen form (0.4727 at 64, 0.3487 at 128) by 3% to 8%, as on Qwen3-0.6B (5.9% at 64)
- the count ends within 2% of K

## c. Health flags

- reached the count: yes (active_count 1794 against K 1792, +0.1%)
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.517 against train_kl_window_mean 0.541 over the last 10% of steps (-4.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.536 | 0.548 [-2.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.516 | 0.510 [+1.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.514 | 0.510 [+0.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1794 | 1792 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1050: selection numbers at 90% of their final movement
- step 1500: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2550: spike: one training batch at 2.74 nats against a mean of 0.627 before it
- step 2700: spike: one training batch at 2.28 nats against a mean of 0.642 before it
- step 3200: spike: one training batch at 2.78 nats against a mean of 0.581 before it
- step 3400: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.508 nats
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.139) from here on
- step 5000: kept set never stops changing (final rate 0.289 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.75 | - | 1200 | - | 0 | 0.131 | 0 | 0 |
| 10 | 5.52 | 6.11 | 2770 | 0.988 | 0.00524 | 0.144 | 0.107 | 0.00117 |
| 20 | 3.95 | 4.39 | 7940 | 6.44 | 0.0215 | 0.110 | 0.286 | 0.00220 |
| 40 | 1.84 | 1.92 | 6150 | 11.4 | 0.122 | 0.157 | 0.631 | 0.00383 |
| 60 | 1.31 | 1.38 | 4740 | 13.9 | 0.287 | 0.190 | 0.947 | 0.00530 |
| 120 | 1.14 | 1.14 | 2560 | 17.4 | 0.803 | 0.239 | 1.84 | 0.00908 |
| 220 | 0.984 | 1.10 | 1620 | 17.2 | 1.14 | 0.259 | 2.87 | 0.0120 |
| 420 | 0.844 | 0.918 | 1590 | 15.2 | 1.27 | 0.269 | 4.20 | 0.0137 |
| 800 | 0.778 | 0.806 | 1700 | 10.2 | 1.42 | 0.287 | 6.05 | 0.0152 |
| 1450 | 0.620 | 0.682 | 1630 | 1.64 | 1.53 | 0.297 | 8.17 | 0.0164 |
| 2700 | 0.579 | 0.644 | 1760 | 0.704 | 1.62 | 0.322 | 10.8 | 0.0183 |
| 5000 | 0.514 | 0.533 | 1790 | 0.139 | 1.65 | 0.325 | 11.5 | 0.0183 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 29.8 | 0.536 | 0.220 | 0.243 | 0.0804 | 0.550 | 1.44 | 1.43 |
| 1 | 34.0 | 0.427 | 0.193 | 0.380 | 0.0558 | 1.26 | 1.84 | 1.67 |
| 2 | 24.5 | 0.543 | 0.199 | 0.258 | 0.0680 | 1.25 | 1.94 | 1.71 |
| 3 | 23.1 | 0.492 | 0.143 | 0.365 | 0.0690 | 1.28 | 1.95 | 1.73 |
| 4 | 24.8 | 0.633 | 0.151 | 0.217 | 0.0725 | 1.18 | 1.99 | 1.71 |
| 5 | 36.3 | 0.682 | 0.145 | 0.173 | 0.0690 | 1.04 | 1.94 | 1.72 |
| 6 | 38.0 | 0.712 | 0.140 | 0.148 | 0.0652 | 1.08 | 2.01 | 1.77 |
| 7 | 29.3 | 0.691 | 0.141 | 0.169 | 0.0498 | 1.05 | 1.97 | 1.79 |
| 8 | 34.9 | 0.714 | 0.132 | 0.155 | 0.0460 | 1.03 | 2.06 | 1.85 |
| 9 | 35.2 | 0.671 | 0.111 | 0.217 | 0.0478 | 0.945 | 2.07 | 1.89 |
| 10 | 41.3 | 0.564 | 0.0911 | 0.345 | 0.0478 | 0.940 | 2.04 | 1.96 |
| 11 | 36.5 | 0.656 | 0.108 | 0.235 | 0.0398 | 0.996 | 1.97 | 1.97 |
| 12 | 33.7 | 0.671 | 0.117 | 0.212 | 0.0338 | 1.09 | 1.99 | 2.00 |
| 13 | 34.5 | 0.675 | 0.112 | 0.213 | 0.0300 | 1.12 | 2.00 | 2.03 |
| 14 | 38.6 | 0.707 | 0.103 | 0.190 | 0.0293 | 1.16 | 2.02 | 2.06 |
| 15 | 40.5 | 0.658 | 0.0945 | 0.248 | 0.0307 | 1.22 | 2.09 | 2.20 |
| 16 | 97.8 | 0.787 | 0.0507 | 0.162 | 0.0400 | 1.40 | 2.37 | 2.29 |
| 17 | 59.8 | 0.710 | 0.0424 | 0.247 | 0.0262 | 1.75 | 2.49 | 2.36 |
| 18 | 72.6 | 0.724 | 0.0367 | 0.240 | 0.0275 | 2.38 | 2.52 | 2.55 |
| 19 | 90.3 | 0.740 | 0.0255 | 0.235 | 0.0283 | 2.90 | 2.62 | 2.64 |
| 20 | 98.3 | 0.683 | 0.0179 | 0.299 | 0.0194 | 3.81 | 2.59 | 2.72 |
| 21 | 105 | 0.685 | 0.0135 | 0.302 | 0.0171 | 5.14 | 2.58 | 2.73 |
| 22 | 106 | 0.642 | 0.0109 | 0.347 | 0.0124 | 6.45 | 2.55 | 2.73 |
| 23 | 116 | 0.642 | 0.0100 | 0.348 | 0.00903 | 8.45 | 2.59 | 2.70 |
| 24 | 117 | 0.552 | 0.00723 | 0.441 | 0.0119 | 8.04 | 2.42 | 2.72 |
| 25 | 126 | 0.551 | 0.00630 | 0.443 | 0.0136 | 6.91 | 2.36 | 2.75 |
| 26 | 134 | 0.433 | 0.00450 | 0.563 | 0.0248 | 6.31 | 2.14 | 2.78 |
| 27 | 136 | 0.282 | 0.00177 | 0.716 | 0.0433 | 4.95 | 1.49 | 2.72 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.495
