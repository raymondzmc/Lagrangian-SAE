# Digest: il06-joint-lr0.0001-order0-K1792-s42

## a. Header

- run: il06-joint-lr0.0001-order0-K1792-s42
- parent: il06-joint-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the data order is 0 in place of 42; the seed stays 42
- config diff from the parent:
  - data.order_seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B1 for the joint arm, noise from the data order alone.

**Predictions**

- validation and test KL within 5% of the joint reference: the three seeds of 26 Nov had a standard deviation of 2.4% at 5% and 1.5% at 1% for this arm

## c. Health flags

- reached the count: no (active_count 1762 against K 1792, -1.7%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.25% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.386 against train_kl_window_mean 0.382 over the last 10% of steps (+1.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.378 | 0.435 [-13.0%] | 0.989 [-61.8%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.383 | 0.429 [-10.7%] | 0.961 [-60.2%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.391 | 0.429 [-8.7%] | 0.957 [-59.1%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1762 | 1792 | 1763 | - |
| trained numbers (count) | 58834944 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: spike: one training batch at 1.28 nats against a mean of 0.627 before it
- step 1100: spike: one training batch at 1.65 nats against a mean of 0.583 before it
- step 1400: spike: one training batch at 1.18 nats against a mean of 0.535 before it
- step 1800: selection numbers at 90% of their final movement
- step 1950: output_share_from_bypass at 90% of its final value
- step 2300: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.382 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0405) from here on
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.54 | - | 2080 | - | 0 | 0.203 | 0 | 0 |
| 10 | 3.81 | 4.01 | 4490 | 2.11 | 0.00536 | 0.184 | 0.169 | 0.00433 |
| 20 | 2.39 | 2.46 | 4030 | 2.92 | 0.0203 | 0.202 | 0.402 | 0.00942 |
| 40 | 1.20 | 1.25 | 2940 | 4.44 | 0.0934 | 0.253 | 0.837 | 0.0169 |
| 60 | 1.02 | 1.08 | 2210 | 5.03 | 0.214 | 0.298 | 1.19 | 0.0203 |
| 120 | 0.850 | 0.875 | 1610 | 4.32 | 0.370 | 0.329 | 2.47 | 0.0278 |
| 220 | 0.711 | 0.714 | 1650 | 3.76 | 0.429 | 0.350 | 3.86 | 0.0315 |
| 420 | 0.635 | 0.642 | 1710 | 2.74 | 0.532 | 0.374 | 5.90 | 0.0371 |
| 800 | 0.567 | 0.585 | 1730 | 1.27 | 0.678 | 0.391 | 8.83 | 0.0446 |
| 1450 | 0.513 | 0.551 | 1780 | 0.337 | 0.832 | 0.408 | 12.5 | 0.0538 |
| 2700 | 0.454 | 0.462 | 1780 | 0.159 | 0.959 | 0.414 | 15.3 | 0.0604 |
| 5000 | 0.391 | 0.375 | 1760 | 0.0405 | 0.980 | 0.416 | 16.2 | 0.0630 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 50.8 | 0.479 | 0.305 | 0.216 | 0.0971 | 0.407 | 1.83 | 1.60 |
| 1 | 34.6 | 0.401 | 0.306 | 0.293 | 0.0960 | 0.722 | 2.50 | 2.04 |
| 2 | 27.9 | 0.410 | 0.310 | 0.280 | 0.0800 | 0.712 | 2.74 | 2.28 |
| 3 | 26.3 | 0.511 | 0.253 | 0.236 | 0.0707 | 0.792 | 2.87 | 2.37 |
| 4 | 28.5 | 0.584 | 0.245 | 0.171 | 0.0678 | 0.818 | 2.97 | 2.36 |
| 5 | 34.3 | 0.581 | 0.251 | 0.168 | 0.0635 | 0.737 | 2.90 | 2.31 |
| 6 | 37.9 | 0.638 | 0.243 | 0.119 | 0.0586 | 0.750 | 3.08 | 2.37 |
| 7 | 31.7 | 0.611 | 0.240 | 0.149 | 0.0450 | 0.733 | 2.96 | 2.41 |
| 8 | 32.4 | 0.612 | 0.236 | 0.152 | 0.0389 | 0.689 | 3.00 | 2.38 |
| 9 | 32.1 | 0.586 | 0.220 | 0.194 | 0.0383 | 0.668 | 2.91 | 2.47 |
| 10 | 39.7 | 0.533 | 0.200 | 0.267 | 0.0366 | 0.701 | 2.78 | 2.60 |
| 11 | 33.7 | 0.560 | 0.233 | 0.208 | 0.0348 | 0.723 | 2.88 | 2.66 |
| 12 | 33.4 | 0.566 | 0.228 | 0.206 | 0.0305 | 0.690 | 2.84 | 2.65 |
| 13 | 31.8 | 0.579 | 0.220 | 0.200 | 0.0271 | 0.731 | 2.88 | 2.73 |
| 14 | 40.7 | 0.600 | 0.206 | 0.194 | 0.0276 | 0.761 | 2.94 | 2.79 |
| 15 | 42.0 | 0.562 | 0.190 | 0.248 | 0.0342 | 0.771 | 3.00 | 2.99 |
| 16 | 101 | 0.703 | 0.125 | 0.172 | 0.0372 | 0.793 | 3.17 | 3.10 |
| 17 | 66.7 | 0.693 | 0.109 | 0.198 | 0.0301 | 0.922 | 3.43 | 3.15 |
| 18 | 83.4 | 0.696 | 0.106 | 0.198 | 0.0303 | 1.06 | 3.51 | 3.43 |
| 19 | 113 | 0.706 | 0.0811 | 0.213 | 0.0321 | 1.11 | 3.28 | 3.59 |
| 20 | 108 | 0.676 | 0.0689 | 0.255 | 0.0264 | 1.30 | 3.47 | 3.65 |
| 21 | 113 | 0.667 | 0.0489 | 0.284 | 0.0232 | 1.65 | 3.42 | 3.69 |
| 22 | 90.4 | 0.625 | 0.0438 | 0.331 | 0.0173 | 2.07 | 3.44 | 3.65 |
| 23 | 80.6 | 0.637 | 0.0407 | 0.323 | 0.0165 | 2.50 | 3.52 | 3.62 |
| 24 | 86.6 | 0.576 | 0.0332 | 0.391 | 0.0146 | 2.51 | 3.47 | 3.67 |
| 25 | 104 | 0.591 | 0.0332 | 0.376 | 0.0160 | 2.24 | 3.52 | 3.81 |
| 26 | 150 | 0.614 | 0.0279 | 0.358 | 0.0208 | 1.93 | 3.38 | 3.93 |
| 27 | 108 | 0.419 | 0.0115 | 0.570 | 0.0284 | 2.28 | 2.43 | 4.01 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.505
