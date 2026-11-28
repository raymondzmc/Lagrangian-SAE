# Digest: il06-joint-cut-bw0.5-thr0.01-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.01-fresh-b1-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' rate is 0.01 in place of 0.005, with the kernel's width 0.5
- config diff from the parent:
  - optim.lr: 0.005 -> 0.01

## b. Hypothesis and predictions

**Hypothesis**

Round 5: the rate 0.01 alone was 0.7% below the kept form at 128 (inside what can be read) and 2.7% above it at 64. With a wider kernel each step's gradient is less noisy, so a higher rate may be usable. At 128 a layer, seed 42 (validation): baseline 0.3339, kept form 0.2898, the kept form with kernel width 0.5 0.2837; the pass line is 0.2838.

**Predictions**

- within 1% of the width-0.5 run
- 1% or more below it: with less noise the thresholds can move faster

## c. Health flags

- reached the count: yes (active_count 3574 against K 3584, -0.3%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.21% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.276 against train_kl_window_mean 0.286 over the last 10% of steps (-3.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.288 | 0.334 [-13.8%] | - | 0.284 [+1.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.272 | 0.318 [-14.5%] | - | 0.273 [-0.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.275 | 0.318 [-13.6%] | - | 0.273 [+0.9%] |
| active_count, final step (neurons per token; nearer K is better) | 3574 | 3584 | - | 3581 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 1.52 nats against a mean of 0.498 before it
- step 950: spike: one training batch at 1.66 nats against a mean of 0.502 before it
- step 1600: spike: one training batch at 1.13 nats against a mean of 0.395 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4650: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.272 nats
- step 5000: multiplier within 1% of its final value (0.118) from here on
- step 5000: kept set never stops changing (final rate 0.213 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000125)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.48 | 1.22 | 4290 | 0.272 | 0.00195 | 0.722 | 0.164 | 0.00316 |
| 20 | 0.859 | 0.885 | 4320 | 0.521 | 0.00489 | 0.723 | 0.388 | 0.00692 |
| 40 | 0.564 | 0.610 | 4370 | 0.955 | 0.0125 | 0.729 | 0.800 | 0.0118 |
| 60 | 0.512 | 0.523 | 4180 | 1.32 | 0.0311 | 0.739 | 1.19 | 0.0144 |
| 120 | 0.506 | 0.525 | 3440 | 1.37 | 0.139 | 0.723 | 2.74 | 0.0218 |
| 220 | 0.463 | 0.476 | 3540 | 1.16 | 0.161 | 0.713 | 4.54 | 0.0275 |
| 420 | 0.561 | 0.532 | 3660 | 1.04 | 0.244 | 0.711 | 7.61 | 0.0377 |
| 800 | 0.446 | 0.498 | 3490 | 0.483 | 0.312 | 0.672 | 10.9 | 0.0456 |
| 1450 | 0.388 | 0.418 | 3580 | 0.168 | 0.337 | 0.637 | 13.8 | 0.0510 |
| 2700 | 0.342 | 0.361 | 3550 | 0.173 | 0.357 | 0.611 | 16.3 | 0.0572 |
| 5000 | 0.275 | 0.290 | 3570 | 0.118 | 0.340 | 0.585 | 16.9 | 0.0591 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 135 | 0.493 | 0.310 | 0.197 | 0.0798 | 0.166 | 2.44 | 2.02 |
| 1 | 83.0 | 0.445 | 0.290 | 0.265 | 0.0743 | 0.308 | 2.85 | 2.36 |
| 2 | 77.9 | 0.464 | 0.300 | 0.235 | 0.0720 | 0.332 | 3.29 | 2.69 |
| 3 | 70.3 | 0.539 | 0.257 | 0.204 | 0.0650 | 0.356 | 3.32 | 2.76 |
| 4 | 72.0 | 0.601 | 0.252 | 0.147 | 0.0628 | 0.386 | 3.27 | 2.81 |
| 5 | 82.4 | 0.601 | 0.253 | 0.146 | 0.0601 | 0.368 | 3.26 | 2.78 |
| 6 | 83.1 | 0.652 | 0.246 | 0.102 | 0.0533 | 0.390 | 3.41 | 2.85 |
| 7 | 70.4 | 0.643 | 0.231 | 0.127 | 0.0419 | 0.427 | 3.39 | 2.88 |
| 8 | 70.2 | 0.636 | 0.233 | 0.131 | 0.0354 | 0.459 | 3.42 | 2.87 |
| 9 | 77.0 | 0.628 | 0.213 | 0.160 | 0.0324 | 0.388 | 3.28 | 2.89 |
| 10 | 94.1 | 0.585 | 0.193 | 0.222 | 0.0334 | 0.309 | 3.22 | 2.95 |
| 11 | 93.4 | 0.645 | 0.198 | 0.158 | 0.0283 | 0.292 | 3.29 | 2.96 |
| 12 | 94.8 | 0.637 | 0.195 | 0.169 | 0.0269 | 0.292 | 3.31 | 2.98 |
| 13 | 87.9 | 0.645 | 0.196 | 0.159 | 0.0227 | 0.357 | 3.32 | 3.03 |
| 14 | 104 | 0.662 | 0.180 | 0.158 | 0.0242 | 0.336 | 3.30 | 3.07 |
| 15 | 117 | 0.634 | 0.164 | 0.203 | 0.0283 | 0.284 | 3.27 | 3.13 |
| 16 | 215 | 0.737 | 0.112 | 0.151 | 0.0264 | 0.237 | 3.13 | 3.20 |
| 17 | 147 | 0.721 | 0.102 | 0.177 | 0.0214 | 0.247 | 3.30 | 3.25 |
| 18 | 178 | 0.731 | 0.0933 | 0.175 | 0.0201 | 0.241 | 3.30 | 3.35 |
| 19 | 236 | 0.739 | 0.0696 | 0.191 | 0.0196 | 0.298 | 3.21 | 3.43 |
| 20 | 206 | 0.707 | 0.0576 | 0.236 | 0.0164 | 0.233 | 3.14 | 3.44 |
| 21 | 191 | 0.688 | 0.0411 | 0.271 | 0.0142 | 0.229 | 3.09 | 3.41 |
| 22 | 150 | 0.647 | 0.0370 | 0.316 | 0.0113 | 0.384 | 3.14 | 3.35 |
| 23 | 138 | 0.667 | 0.0344 | 0.299 | 0.0101 | 0.579 | 3.23 | 3.32 |
| 24 | 146 | 0.615 | 0.0273 | 0.357 | 0.00927 | 0.593 | 3.24 | 3.34 |
| 25 | 173 | 0.636 | 0.0285 | 0.336 | 0.00876 | 0.462 | 3.27 | 3.42 |
| 26 | 226 | 0.641 | 0.0258 | 0.333 | 0.0140 | 0.240 | 3.09 | 3.50 |
| 27 | 155 | 0.433 | 0.0111 | 0.556 | 0.0319 | 0.339 | 2.40 | 3.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
