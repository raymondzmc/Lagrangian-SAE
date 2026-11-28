# Digest: il06-joint-cut-bw0.5-thr0.005-corr3e-05-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-corr3e-05-fresh-b1-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the correction's rate is 3e-5 in place of 1e-4, with the kernel's width 0.5
- config diff from the parent:
  - trainable.correction_lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Round 5 left the correction's rate inconclusive for this form: 3e-5 was 1.4% better on validation and 0.3% on test. A combined run with the kept width. At 128 a layer, seed 42 (validation): baseline 0.3339, kept form 0.2898, the kept form with kernel width 0.5 0.2837; the pass line is 0.2838.

**Predictions**

- within 1% of the width-0.5 run: the rate is not a lever, and 1e-4 stays
- 1% or more below it on validation: the two changes add

## c. Health flags

- reached the count: yes (active_count 3582 against K 3584, -0.1%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.82% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.277 against train_kl_window_mean 0.284 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.284 | 0.334 [-15.0%] | - | 0.284 [+0.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.272 | 0.318 [-14.6%] | - | 0.273 [-0.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.272 | 0.318 [-14.6%] | - | 0.273 [-0.4%] |
| active_count, final step (neurons per token; nearer K is better) | 3582 | 3584 | - | 3581 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1750: selection numbers at 90% of their final movement
- step 2050: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 3900: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.272 nats
- step 5000: multiplier within 1% of its final value (0.157) from here on
- step 5000: kept set never stops changing (final rate 0.222 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.67 | 1.34 | 3950 | 0.186 | 0.00103 | 0.746 | 0.0551 | 0.00122 |
| 20 | 1.38 | 1.06 | 4290 | 0.389 | 0.00291 | 0.720 | 0.162 | 0.00329 |
| 40 | 0.739 | 0.768 | 4170 | 0.700 | 0.00707 | 0.737 | 0.349 | 0.00672 |
| 60 | 0.594 | 0.614 | 4140 | 1.06 | 0.0133 | 0.740 | 0.521 | 0.00917 |
| 120 | 0.521 | 0.540 | 3610 | 1.52 | 0.0764 | 0.738 | 1.05 | 0.0140 |
| 220 | 0.472 | 0.483 | 3460 | 1.26 | 0.103 | 0.719 | 1.66 | 0.0179 |
| 420 | 0.422 | 0.425 | 3490 | 0.918 | 0.121 | 0.704 | 2.47 | 0.0214 |
| 800 | 0.373 | 0.392 | 3530 | 0.389 | 0.146 | 0.679 | 3.54 | 0.0255 |
| 1450 | 0.335 | 0.355 | 3550 | 0.234 | 0.178 | 0.650 | 4.75 | 0.0299 |
| 2700 | 0.304 | 0.317 | 3550 | 0.206 | 0.204 | 0.624 | 5.97 | 0.0344 |
| 5000 | 0.272 | 0.287 | 3580 | 0.157 | 0.209 | 0.609 | 6.43 | 0.0360 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.596 | 0.164 | 0.240 | 0.0527 | 0.0992 | 0.773 | 0.710 |
| 1 | 94.6 | 0.483 | 0.177 | 0.341 | 0.0466 | 0.171 | 1.04 | 0.965 |
| 2 | 91.8 | 0.511 | 0.182 | 0.307 | 0.0545 | 0.161 | 1.11 | 1.05 |
| 3 | 85.7 | 0.572 | 0.152 | 0.276 | 0.0487 | 0.176 | 1.15 | 1.08 |
| 4 | 84.7 | 0.639 | 0.161 | 0.201 | 0.0476 | 0.190 | 1.18 | 1.10 |
| 5 | 92.1 | 0.652 | 0.164 | 0.184 | 0.0472 | 0.171 | 1.16 | 1.10 |
| 6 | 90.3 | 0.708 | 0.161 | 0.131 | 0.0444 | 0.189 | 1.22 | 1.15 |
| 7 | 76.4 | 0.690 | 0.152 | 0.158 | 0.0332 | 0.213 | 1.19 | 1.17 |
| 8 | 74.2 | 0.683 | 0.157 | 0.160 | 0.0281 | 0.228 | 1.24 | 1.18 |
| 9 | 78.3 | 0.660 | 0.142 | 0.198 | 0.0258 | 0.190 | 1.20 | 1.19 |
| 10 | 95.8 | 0.602 | 0.128 | 0.270 | 0.0244 | 0.163 | 1.18 | 1.23 |
| 11 | 91.9 | 0.675 | 0.133 | 0.193 | 0.0225 | 0.162 | 1.19 | 1.23 |
| 12 | 93.7 | 0.664 | 0.132 | 0.204 | 0.0209 | 0.164 | 1.20 | 1.24 |
| 13 | 87.2 | 0.674 | 0.131 | 0.194 | 0.0177 | 0.187 | 1.21 | 1.26 |
| 14 | 102 | 0.688 | 0.123 | 0.189 | 0.0178 | 0.182 | 1.23 | 1.28 |
| 15 | 115 | 0.647 | 0.119 | 0.234 | 0.0196 | 0.175 | 1.27 | 1.32 |
| 16 | 206 | 0.755 | 0.0776 | 0.168 | 0.0198 | 0.241 | 1.29 | 1.38 |
| 17 | 142 | 0.719 | 0.0726 | 0.209 | 0.0150 | 0.177 | 1.39 | 1.40 |
| 18 | 168 | 0.729 | 0.0656 | 0.205 | 0.0150 | 0.196 | 1.38 | 1.45 |
| 19 | 217 | 0.731 | 0.0467 | 0.222 | 0.0148 | 0.294 | 1.35 | 1.47 |
| 20 | 194 | 0.689 | 0.0377 | 0.273 | 0.0126 | 0.223 | 1.32 | 1.47 |
| 21 | 183 | 0.662 | 0.0268 | 0.311 | 0.0103 | 0.198 | 1.31 | 1.46 |
| 22 | 150 | 0.619 | 0.0232 | 0.357 | 0.00829 | 0.231 | 1.29 | 1.44 |
| 23 | 141 | 0.643 | 0.0215 | 0.336 | 0.00697 | 0.375 | 1.29 | 1.41 |
| 24 | 151 | 0.587 | 0.0163 | 0.396 | 0.00633 | 0.391 | 1.27 | 1.40 |
| 25 | 175 | 0.613 | 0.0157 | 0.371 | 0.00615 | 0.301 | 1.27 | 1.40 |
| 26 | 218 | 0.629 | 0.0122 | 0.359 | 0.00781 | 0.175 | 1.24 | 1.42 |
| 27 | 155 | 0.392 | 0.00424 | 0.604 | 0.00680 | 0.222 | 0.902 | 1.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.497
