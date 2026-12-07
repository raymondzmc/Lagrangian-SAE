# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s0

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s0
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2286 against K 2304, -0.8%)
- NaN or spike: yes (0 non-finite values, 20 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -6.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.616 against train_kl_window_mean 0.692 over the last 10% of steps (-10.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.695 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.610 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.611 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2286 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 420: spike: one training batch at 3.47 nats against a mean of 0.883 before it
- step 500: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 3650: spike: one training batch at 2.68 nats against a mean of 0.773 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4200: spike: one training batch at 3.09 nats against a mean of 0.723 before it
- step 4850: best validation_kl on the probe batch: 0.594 nats
- step 4850: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.365 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.02 | - | 2110 | 0.509 | 0 | 0 |
| 10 | 5.33 | 5.58 | 3460 | 0.561 | 0.172 | 0.00363 |
| 20 | 2.94 | 3.98 | 3050 | 0.601 | 0.498 | 0.00870 |
| 40 | 1.17 | 1.37 | 2630 | 0.695 | 1.16 | 0.0147 |
| 60 | 1.02 | 1.11 | 2230 | 0.701 | 1.71 | 0.0185 |
| 120 | 0.890 | 1.01 | 2200 | 0.693 | 3.73 | 0.0257 |
| 220 | 0.867 | 1.03 | 2260 | 0.694 | 6.46 | 0.0303 |
| 420 | 1.75 | 1.59 | 2230 | 0.660 | 10.1 | 0.0413 |
| 800 | 0.942 | 1.05 | 2180 | 0.691 | 16.1 | 0.0493 |
| 1450 | 0.792 | 0.904 | 2260 | 0.684 | 20.5 | 0.0508 |
| 2700 | 0.693 | 0.781 | 2280 | 0.675 | 24.8 | 0.0550 |
| 5000 | 0.611 | 0.708 | 2290 | 0.662 | 26.1 | 0.0567 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.1 | 0.335 | 0.387 | 0.278 | 0.111 | 3.32 | 3.34 |
| 1 | 67.8 | 0.331 | 0.460 | 0.210 | 0.0655 | 3.69 | 3.03 |
| 2 | 72.1 | 0.447 | 0.401 | 0.152 | 0.0416 | 3.62 | 3.02 |
| 3 | 75.7 | 0.526 | 0.324 | 0.150 | 0.0237 | 4.14 | 3.21 |
| 4 | 72.5 | 0.443 | 0.246 | 0.312 | 0.0390 | 4.15 | 3.35 |
| 5 | 72.2 | 0.516 | 0.207 | 0.278 | 0.0348 | 4.36 | 3.49 |
| 6 | 64.7 | 0.559 | 0.203 | 0.237 | 0.0451 | 4.15 | 3.55 |
| 7 | 63.7 | 0.624 | 0.225 | 0.150 | 0.0279 | 4.20 | 3.62 |
| 8 | 62.3 | 0.664 | 0.208 | 0.128 | 0.0360 | 4.15 | 3.64 |
| 9 | 63.7 | 0.650 | 0.208 | 0.142 | 0.0334 | 4.08 | 3.63 |
| 10 | 64.0 | 0.637 | 0.206 | 0.157 | 0.0350 | 4.19 | 3.62 |
| 11 | 62.1 | 0.620 | 0.215 | 0.165 | 0.0356 | 4.20 | 3.62 |
| 12 | 62.6 | 0.626 | 0.201 | 0.174 | 0.0378 | 4.26 | 3.63 |
| 13 | 61.0 | 0.636 | 0.216 | 0.147 | 0.0357 | 4.31 | 3.62 |
| 14 | 62.4 | 0.640 | 0.218 | 0.142 | 0.0325 | 4.32 | 3.63 |
| 15 | 62.6 | 0.661 | 0.222 | 0.116 | 0.0324 | 4.34 | 3.63 |
| 16 | 62.7 | 0.603 | 0.202 | 0.195 | 0.0270 | 4.28 | 3.66 |
| 17 | 62.0 | 0.630 | 0.224 | 0.146 | 0.0295 | 4.24 | 3.72 |
| 18 | 63.3 | 0.673 | 0.217 | 0.109 | 0.0282 | 4.22 | 3.74 |
| 19 | 63.8 | 0.638 | 0.179 | 0.182 | 0.0277 | 4.27 | 3.79 |
| 20 | 61.8 | 0.694 | 0.182 | 0.124 | 0.0255 | 4.48 | 3.82 |
| 21 | 62.2 | 0.745 | 0.171 | 0.0838 | 0.0304 | 4.48 | 3.87 |
| 22 | 61.2 | 0.736 | 0.133 | 0.131 | 0.0373 | 4.59 | 4.03 |
| 23 | 60.1 | 0.718 | 0.102 | 0.180 | 0.0366 | 4.69 | 4.09 |
| 24 | 60.1 | 0.685 | 0.0797 | 0.235 | 0.0294 | 4.65 | 4.18 |
| 25 | 61.5 | 0.737 | 0.0767 | 0.186 | 0.0274 | 4.71 | 4.26 |
| 26 | 62.2 | 0.718 | 0.0678 | 0.214 | 0.0265 | 4.77 | 4.32 |
| 27 | 61.9 | 0.725 | 0.0625 | 0.213 | 0.0296 | 4.82 | 4.39 |
| 28 | 61.6 | 0.706 | 0.0520 | 0.242 | 0.0309 | 4.82 | 4.46 |
| 29 | 60.9 | 0.670 | 0.0430 | 0.287 | 0.0232 | 4.82 | 4.50 |
| 30 | 58.8 | 0.622 | 0.0367 | 0.341 | 0.0257 | 4.83 | 4.56 |
| 31 | 58.4 | 0.621 | 0.0336 | 0.346 | 0.0345 | 4.80 | 4.60 |
| 32 | 59.8 | 0.660 | 0.0343 | 0.306 | 0.0327 | 4.89 | 4.72 |
| 33 | 60.2 | 0.590 | 0.0278 | 0.382 | 0.0292 | 4.69 | 4.76 |
| 34 | 65.6 | 0.334 | 0.0158 | 0.650 | 0.0569 | 4.45 | 4.72 |
| 35 | 71.2 | 0.595 | 0.00645 | 0.398 | 0.102 | 3.17 | 4.53 |

## h. Anomalies

- the probe took 2690 of 25200 seconds, over the 10% allowed
