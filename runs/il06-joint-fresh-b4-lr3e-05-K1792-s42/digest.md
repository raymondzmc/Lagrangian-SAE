# Digest: il06-joint-fresh-b4-lr3e-05-K1792-s42

## a. Header

- run: il06-joint-fresh-b4-lr3e-05-K1792-s42
- parent: il06-joint-fresh-b2-lr3e-05-K1792-s42
- git commit: b12478d89a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 4 times 40,000 contexts, each read once; the correction at 3e-05
- config diff from the parent:
  - optim.train_contexts: 80000 -> 160000
  - trainable.mask.average_from_step: 9500 -> 19000

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b4-lr3e-05-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: yes (active_count 1791 against K 1792, -0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.82% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.314 against train_kl_window_mean 0.316 over the last 10% of steps (-0.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.315 | 0.361 [-12.8%] | 0.989 [-68.2%] | 0.379 [-17.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.311 | 0.352 [-11.5%] | 0.961 [-67.6%] | 0.363 [-14.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.311 | 0.352 [-11.5%] | 0.957 [-67.5%] | 0.362 [-14.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1791 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 20000 | 20000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 360: spike: one training batch at 1.43 nats against a mean of 0.708 before it
- step 3700: spike: one training batch at 0.924 nats against a mean of 0.462 before it
- step 5450: selection numbers at 90% of their final movement
- step 8600: output_share_from_bypass at 90% of its final value
- step 9900: re-mixing matrix at 90% of its final change
- step 10350: bypass matrix at 90% of its final norm
- step 13650: spike: one training batch at 0.775 nats against a mean of 0.344 before it
- step 13700: correction_update_to_weight_ratio under 1e-4 from here on
- step 19450: best validation_kl on the probe batch: 0.309 nats
- step 19900: active_count within 1% of K from here on
- step 20000: multiplier within 1% of its final value (0.176) from here on
- step 20000: kept set never stops changing (final rate 0.190 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 4.33 | 4.19 | 3480 | 0.800 | 0.00557 | 0.189 | 0.0602 | 0.00179 |
| 20 | 3.38 | 3.31 | 4390 | 2.65 | 0.0181 | 0.191 | 0.160 | 0.00408 |
| 50 | 1.44 | 1.55 | 2560 | 4.21 | 0.134 | 0.274 | 0.447 | 0.0103 |
| 100 | 1.05 | 1.08 | 1620 | 4.15 | 0.364 | 0.323 | 0.882 | 0.0176 |
| 210 | 0.803 | 0.830 | 1650 | 3.64 | 0.435 | 0.350 | 1.46 | 0.0211 |
| 450 | 0.656 | 0.677 | 1730 | 2.55 | 0.530 | 0.374 | 2.31 | 0.0239 |
| 950 | 0.544 | 0.572 | 1760 | 0.710 | 0.663 | 0.390 | 3.58 | 0.0287 |
| 2050 | 0.484 | 0.493 | 1780 | 0.228 | 0.852 | 0.390 | 5.69 | 0.0362 |
| 4350 | 0.426 | 0.435 | 1790 | 0.261 | 1.14 | 0.385 | 8.98 | 0.0475 |
| 9350 | 0.361 | 0.375 | 1790 | 0.106 | 1.40 | 0.382 | 12.9 | 0.0601 |
| 20000 | 0.311 | 0.319 | 1790 | 0.176 | 1.37 | 0.393 | 14.5 | 0.0659 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 36.8 | 0.477 | 0.295 | 0.229 | 0.0815 | 0.701 | 2.06 | 1.60 |
| 1 | 19.6 | 0.381 | 0.282 | 0.337 | 0.0684 | 1.31 | 2.25 | 1.86 |
| 2 | 20.1 | 0.401 | 0.292 | 0.307 | 0.0713 | 1.18 | 2.36 | 2.02 |
| 3 | 19.2 | 0.478 | 0.254 | 0.268 | 0.0684 | 1.31 | 2.52 | 2.19 |
| 4 | 21.6 | 0.550 | 0.253 | 0.197 | 0.0628 | 1.28 | 2.58 | 2.28 |
| 5 | 27.5 | 0.541 | 0.265 | 0.195 | 0.0589 | 1.11 | 2.63 | 2.28 |
| 6 | 30.0 | 0.594 | 0.270 | 0.136 | 0.0563 | 1.11 | 2.77 | 2.39 |
| 7 | 26.7 | 0.578 | 0.257 | 0.165 | 0.0403 | 1.12 | 2.74 | 2.46 |
| 8 | 28.8 | 0.567 | 0.265 | 0.168 | 0.0382 | 1.06 | 2.84 | 2.48 |
| 9 | 29.1 | 0.537 | 0.247 | 0.215 | 0.0372 | 1.01 | 2.73 | 2.59 |
| 10 | 32.9 | 0.493 | 0.216 | 0.291 | 0.0348 | 1.03 | 2.63 | 2.69 |
| 11 | 30.1 | 0.517 | 0.255 | 0.228 | 0.0315 | 1.00 | 2.75 | 2.78 |
| 12 | 28.8 | 0.518 | 0.261 | 0.221 | 0.0305 | 0.981 | 2.77 | 2.84 |
| 13 | 28.1 | 0.529 | 0.249 | 0.222 | 0.0260 | 1.01 | 2.78 | 2.94 |
| 14 | 33.1 | 0.550 | 0.237 | 0.213 | 0.0271 | 1.03 | 2.83 | 3.01 |
| 15 | 39.4 | 0.530 | 0.209 | 0.260 | 0.0311 | 1.03 | 2.87 | 3.16 |
| 16 | 99.7 | 0.671 | 0.139 | 0.189 | 0.0329 | 1.02 | 2.88 | 3.34 |
| 17 | 68.6 | 0.666 | 0.119 | 0.215 | 0.0255 | 1.18 | 3.16 | 3.39 |
| 18 | 95.0 | 0.674 | 0.113 | 0.213 | 0.0242 | 1.33 | 3.16 | 3.56 |
| 19 | 133 | 0.691 | 0.0841 | 0.225 | 0.0243 | 1.39 | 3.04 | 3.66 |
| 20 | 125 | 0.660 | 0.0732 | 0.267 | 0.0198 | 1.57 | 2.98 | 3.67 |
| 21 | 129 | 0.649 | 0.0503 | 0.301 | 0.0161 | 2.10 | 2.92 | 3.59 |
| 22 | 101 | 0.604 | 0.0454 | 0.350 | 0.0133 | 2.72 | 2.83 | 3.49 |
| 23 | 88.9 | 0.623 | 0.0433 | 0.334 | 0.0128 | 3.35 | 2.87 | 3.42 |
| 24 | 94.2 | 0.570 | 0.0351 | 0.394 | 0.0118 | 3.40 | 2.83 | 3.45 |
| 25 | 122 | 0.585 | 0.0355 | 0.379 | 0.0109 | 3.00 | 2.86 | 3.55 |
| 26 | 168 | 0.610 | 0.0289 | 0.361 | 0.0142 | 2.67 | 2.81 | 3.74 |
| 27 | 115 | 0.386 | 0.0115 | 0.603 | 0.0182 | 3.87 | 2.07 | 3.86 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
