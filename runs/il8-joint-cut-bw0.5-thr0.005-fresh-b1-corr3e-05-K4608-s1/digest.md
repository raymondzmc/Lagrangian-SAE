# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s1

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s1
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 3775 against K 4608, -18.1%)
- NaN or spike: yes (0 non-finite values, 27 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.19% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.542 against train_kl_window_mean 0.599 over the last 10% of steps (-9.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.565 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.503 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.525 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3775 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 310: spike: one training batch at 3.62 nats against a mean of 0.757 before it
- step 800: selection numbers at 90% of their final movement
- step 1050: output_share_from_bypass at 90% of its final value
- step 1050: spike: one training batch at 6.38 nats against a mean of 0.797 before it
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2850: spike: one training batch at 2.93 nats against a mean of 0.717 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.525 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.316 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.68 | - | 4650 | - | 0 | 0.544 | 0 | 0 |
| 10 | 3.51 | 4.81 | 8580 | 1.36 | 0.000734 | 0.480 | 0.170 | 0.00327 |
| 20 | 0.982 | 1.90 | 11000 | 3.01 | 0.00252 | 0.396 | 0.479 | 0.00697 |
| 40 | 0.601 | 0.745 | 12600 | 6.83 | 0.0183 | 0.352 | 0.985 | 0.00974 |
| 60 | 0.565 | 0.637 | 11600 | 9.98 | 0.0602 | 0.376 | 1.45 | 0.0118 |
| 120 | 0.593 | 0.695 | 8400 | 15.8 | 0.274 | 0.461 | 3.46 | 0.0173 |
| 220 | 0.680 | 0.757 | 6010 | 20.6 | 0.587 | 0.501 | 6.32 | 0.0252 |
| 420 | 0.844 | 0.787 | 4370 | 23.2 | 1.04 | 0.505 | 10.5 | 0.0347 |
| 800 | 0.805 | 0.880 | 4320 | 21.6 | 1.23 | 0.509 | 15.0 | 0.0416 |
| 1450 | 0.806 | 0.805 | 4140 | 16.5 | 1.36 | 0.495 | 20.4 | 0.0483 |
| 2700 | 0.615 | 0.692 | 3990 | 4.16 | 1.38 | 0.500 | 24.4 | 0.0507 |
| 5000 | 0.525 | 0.598 | 3770 | 0 | 1.36 | 0.480 | 25.6 | 0.0502 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 29.0 | 0.327 | 0.381 | 0.292 | 0.0708 | 0.848 | 3.78 | 3.87 |
| 1 | 97.4 | 0.368 | 0.405 | 0.227 | 0.0310 | 1.06 | 4.21 | 3.33 |
| 2 | 196 | 0.481 | 0.371 | 0.148 | 0.0333 | 1.08 | 4.07 | 3.37 |
| 3 | 121 | 0.536 | 0.315 | 0.150 | 0.0436 | 1.35 | 4.25 | 3.39 |
| 4 | 46.4 | 0.428 | 0.250 | 0.322 | 0.0383 | 1.44 | 4.22 | 3.50 |
| 5 | 70.2 | 0.503 | 0.210 | 0.288 | 0.0374 | 1.40 | 4.25 | 3.53 |
| 6 | 88.4 | 0.550 | 0.195 | 0.255 | 0.0456 | 1.53 | 4.04 | 3.58 |
| 7 | 68.9 | 0.621 | 0.223 | 0.156 | 0.0263 | 1.44 | 4.07 | 3.65 |
| 8 | 67.2 | 0.662 | 0.208 | 0.130 | 0.0362 | 1.39 | 4.06 | 3.64 |
| 9 | 56.0 | 0.638 | 0.209 | 0.153 | 0.0336 | 1.23 | 3.87 | 3.62 |
| 10 | 44.3 | 0.612 | 0.213 | 0.175 | 0.0367 | 1.13 | 3.98 | 3.59 |
| 11 | 44.7 | 0.599 | 0.217 | 0.184 | 0.0390 | 1.17 | 3.98 | 3.59 |
| 12 | 48.7 | 0.607 | 0.202 | 0.191 | 0.0393 | 1.21 | 4.00 | 3.61 |
| 13 | 47.0 | 0.616 | 0.222 | 0.162 | 0.0345 | 1.21 | 3.94 | 3.61 |
| 14 | 43.1 | 0.615 | 0.224 | 0.160 | 0.0356 | 1.19 | 3.99 | 3.63 |
| 15 | 42.3 | 0.633 | 0.233 | 0.134 | 0.0341 | 1.23 | 3.99 | 3.67 |
| 16 | 37.0 | 0.573 | 0.213 | 0.214 | 0.0279 | 1.17 | 3.98 | 3.72 |
| 17 | 36.1 | 0.599 | 0.237 | 0.164 | 0.0289 | 1.19 | 4.01 | 3.79 |
| 18 | 41.2 | 0.649 | 0.227 | 0.124 | 0.0287 | 1.20 | 4.02 | 3.83 |
| 19 | 49.5 | 0.618 | 0.186 | 0.197 | 0.0256 | 1.21 | 4.14 | 3.87 |
| 20 | 56.8 | 0.682 | 0.187 | 0.132 | 0.0240 | 1.28 | 4.35 | 3.91 |
| 21 | 63.6 | 0.735 | 0.175 | 0.0900 | 0.0288 | 1.30 | 4.42 | 3.97 |
| 22 | 67.0 | 0.732 | 0.134 | 0.134 | 0.0329 | 1.26 | 4.49 | 4.10 |
| 23 | 74.3 | 0.714 | 0.103 | 0.183 | 0.0344 | 1.33 | 4.56 | 4.18 |
| 24 | 101 | 0.685 | 0.0790 | 0.236 | 0.0244 | 1.48 | 4.58 | 4.21 |
| 25 | 137 | 0.747 | 0.0733 | 0.180 | 0.0209 | 1.62 | 4.68 | 4.27 |
| 26 | 177 | 0.733 | 0.0632 | 0.204 | 0.0160 | 1.64 | 4.72 | 4.32 |
| 27 | 188 | 0.749 | 0.0559 | 0.195 | 0.0156 | 1.68 | 4.75 | 4.36 |
| 28 | 174 | 0.738 | 0.0444 | 0.217 | 0.0190 | 1.71 | 4.72 | 4.38 |
| 29 | 237 | 0.702 | 0.0360 | 0.262 | 0.0122 | 1.65 | 4.71 | 4.41 |
| 30 | 276 | 0.670 | 0.0294 | 0.301 | 0.0112 | 1.73 | 4.77 | 4.43 |
| 31 | 298 | 0.681 | 0.0254 | 0.294 | 0.0123 | 1.82 | 4.69 | 4.46 |
| 32 | 235 | 0.713 | 0.0255 | 0.262 | 0.0141 | 1.88 | 4.76 | 4.52 |
| 33 | 200 | 0.645 | 0.0211 | 0.334 | 0.0166 | 1.82 | 4.58 | 4.55 |
| 34 | 124 | 0.371 | 0.0143 | 0.615 | 0.0493 | 1.44 | 4.34 | 4.50 |
| 35 | 92.2 | 0.608 | 0.00554 | 0.386 | 0.0545 | 0.620 | 3.15 | 4.35 |

## h. Anomalies

- the mask needs a scale of 0.893 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.499
- the probe took 2740 of 25700 seconds, over the 10% allowed
