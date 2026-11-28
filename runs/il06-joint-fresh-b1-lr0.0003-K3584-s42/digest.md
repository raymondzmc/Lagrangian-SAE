# Digest: il06-joint-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il06-joint-fresh-b1-lr0.0003-K3584-s42
- parent: il06-joint-fresh-b1-lr0.0003-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64; thresholds at 0.1, the correction at 0.0003
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Reference: the joint arm's grid at 128 a layer. At 64 it leads the baseline by 11% to 15%; at 154 a layer on the old text (5%) the lead was 4%, inside the noise.

**Predictions**

- compare with il06-topk-rcorr-fresh-b1-lr0.0003-K3584-s42
- the lead at 128 lies between the 64-a-layer one (11.5% at this budget) and the 154-a-layer one (4%)

## c. Health flags

- reached the count: yes (active_count 3551 against K 3584, -0.9%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.14% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.366 against train_kl_window_mean 0.368 over the last 10% of steps (-0.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.371 | 0.402 [-7.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.360 | 0.395 [-8.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.360 | 0.395 [-8.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3551 | 3584 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: spike: one training batch at 1.76 nats against a mean of 0.657 before it
- step 1700: selection numbers at 90% of their final movement
- step 1800: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 3100: spike: one training batch at 1.25 nats against a mean of 0.475 before it
- step 3700: spike: one training batch at 1.45 nats against a mean of 0.455 before it
- step 4950: best validation_kl on the probe batch: 0.359 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0340) from here on
- step 5000: kept set never stops changing (final rate 0.207 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000251)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.96 | - | 4100 | - | 0 | 0.269 | 0 | 0 |
| 10 | 1.70 | 2.29 | 6910 | 1.36 | 0.00653 | 0.260 | 0.388 | 0.00768 |
| 20 | 0.954 | 1.20 | 6780 | 2.35 | 0.0243 | 0.273 | 0.918 | 0.0153 |
| 40 | 0.681 | 0.726 | 5340 | 3.33 | 0.115 | 0.332 | 1.79 | 0.0206 |
| 60 | 0.646 | 0.671 | 3750 | 3.38 | 0.269 | 0.381 | 2.63 | 0.0245 |
| 120 | 0.782 | 0.801 | 3490 | 3.18 | 0.452 | 0.426 | 7.82 | 0.0425 |
| 220 | 0.691 | 0.652 | 3550 | 2.90 | 0.559 | 0.455 | 11.5 | 0.0473 |
| 420 | 0.697 | 0.664 | 3540 | 2.38 | 0.720 | 0.480 | 17.1 | 0.0595 |
| 800 | 0.620 | 0.683 | 3500 | 1.33 | 0.897 | 0.488 | 24.8 | 0.0728 |
| 1450 | 0.577 | 0.576 | 3530 | 0.251 | 1.06 | 0.488 | 32.2 | 0.0845 |
| 2700 | 0.520 | 0.495 | 3590 | 0.113 | 1.20 | 0.486 | 39.5 | 0.0956 |
| 5000 | 0.360 | 0.366 | 3550 | 0.0340 | 1.21 | 0.488 | 41.7 | 0.0988 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.357 | 0.496 | 0.147 | 0.174 | 0.477 | 6.70 | 4.91 |
| 1 | 77.7 | 0.396 | 0.429 | 0.175 | 0.140 | 0.968 | 7.63 | 5.19 |
| 2 | 71.5 | 0.513 | 0.345 | 0.142 | 0.140 | 0.871 | 7.80 | 5.32 |
| 3 | 64.6 | 0.491 | 0.359 | 0.150 | 0.125 | 0.933 | 7.90 | 5.45 |
| 4 | 68.1 | 0.562 | 0.329 | 0.109 | 0.116 | 0.942 | 7.75 | 5.60 |
| 5 | 80.9 | 0.546 | 0.335 | 0.118 | 0.107 | 0.854 | 7.85 | 5.51 |
| 6 | 83.6 | 0.588 | 0.329 | 0.0829 | 0.0865 | 0.891 | 8.21 | 5.63 |
| 7 | 72.1 | 0.576 | 0.317 | 0.107 | 0.0706 | 0.917 | 8.12 | 5.69 |
| 8 | 75.9 | 0.583 | 0.309 | 0.108 | 0.0595 | 0.877 | 8.05 | 5.64 |
| 9 | 79.9 | 0.572 | 0.291 | 0.137 | 0.0766 | 0.899 | 7.72 | 5.79 |
| 10 | 93.5 | 0.537 | 0.270 | 0.193 | 0.0600 | 0.929 | 7.62 | 6.08 |
| 11 | 97.5 | 0.580 | 0.286 | 0.134 | 0.0477 | 0.967 | 7.97 | 6.26 |
| 12 | 105 | 0.580 | 0.278 | 0.142 | 0.0410 | 0.967 | 8.06 | 6.30 |
| 13 | 98.2 | 0.586 | 0.281 | 0.133 | 0.0383 | 0.997 | 8.07 | 6.42 |
| 14 | 117 | 0.605 | 0.262 | 0.133 | 0.0418 | 1.05 | 8.05 | 6.54 |
| 15 | 118 | 0.574 | 0.242 | 0.184 | 0.0549 | 1.07 | 8.00 | 6.89 |
| 16 | 201 | 0.678 | 0.175 | 0.148 | 0.0637 | 1.07 | 7.59 | 7.03 |
| 17 | 144 | 0.692 | 0.154 | 0.154 | 0.0489 | 1.17 | 8.03 | 7.36 |
| 18 | 170 | 0.700 | 0.143 | 0.157 | 0.0445 | 1.32 | 8.31 | 7.74 |
| 19 | 219 | 0.715 | 0.113 | 0.173 | 0.0448 | 1.32 | 8.07 | 8.08 |
| 20 | 193 | 0.695 | 0.0963 | 0.209 | 0.0347 | 1.46 | 7.99 | 8.22 |
| 21 | 194 | 0.683 | 0.0694 | 0.248 | 0.0320 | 1.80 | 7.83 | 8.29 |
| 22 | 149 | 0.643 | 0.0666 | 0.290 | 0.0247 | 2.24 | 8.08 | 8.21 |
| 23 | 133 | 0.650 | 0.0642 | 0.286 | 0.0227 | 2.67 | 8.26 | 8.21 |
| 24 | 138 | 0.586 | 0.0540 | 0.360 | 0.0241 | 2.80 | 8.28 | 8.39 |
| 25 | 170 | 0.617 | 0.0564 | 0.326 | 0.0217 | 2.78 | 8.34 | 8.74 |
| 26 | 238 | 0.608 | 0.0518 | 0.340 | 0.0446 | 2.57 | 7.81 | 9.04 |
| 27 | 170 | 0.400 | 0.0297 | 0.570 | 0.256 | 3.58 | 6.33 | 8.91 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
