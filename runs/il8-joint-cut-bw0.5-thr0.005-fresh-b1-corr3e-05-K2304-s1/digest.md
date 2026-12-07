# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s1

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s1
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 1786 against K 2304, -22.5%)
- NaN or spike: yes (0 non-finite values, 20 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.84% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.653 against train_kl_window_mean 0.702 over the last 10% of steps (-6.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.663 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.619 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.642 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1786 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 900: selection numbers at 90% of their final movement
- step 1450: output_share_from_bypass at 90% of its final value
- step 2150: bypass matrix at 90% of its final norm
- step 2200: re-mixing matrix at 90% of its final change
- step 3000: spike: one training batch at 3.13 nats against a mean of 0.842 before it
- step 3250: spike: one training batch at 2.77 nats against a mean of 0.738 before it
- step 4100: spike: one training batch at 2.72 nats against a mean of 0.714 before it
- step 4400: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.642 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.347 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.02 | - | 2090 | - | 0 | 0.512 | 0 | 0 |
| 10 | 5.43 | 5.73 | 2990 | 0.895 | 0.000609 | 0.579 | 0.156 | 0.00318 |
| 20 | 2.67 | 4.11 | 5540 | 2.68 | 0.00213 | 0.386 | 0.446 | 0.00805 |
| 40 | 0.873 | 1.07 | 7060 | 7.51 | 0.0182 | 0.308 | 1.08 | 0.0117 |
| 60 | 0.732 | 0.836 | 6700 | 11.5 | 0.0612 | 0.324 | 1.62 | 0.0146 |
| 120 | 1.04 | 0.880 | 4980 | 19.6 | 0.280 | 0.401 | 3.72 | 0.0227 |
| 220 | 0.896 | 1.02 | 3540 | 28.7 | 0.631 | 0.453 | 6.90 | 0.0344 |
| 420 | 1.13 | 1.05 | 2050 | 34.1 | 1.10 | 0.462 | 10.8 | 0.0474 |
| 800 | 0.914 | 0.976 | 2080 | 32.3 | 1.30 | 0.478 | 14.3 | 0.0495 |
| 1450 | 0.882 | 0.875 | 1940 | 26.5 | 1.37 | 0.476 | 18.6 | 0.0538 |
| 2700 | 0.723 | 0.787 | 1950 | 14.6 | 1.47 | 0.480 | 23.4 | 0.0590 |
| 5000 | 0.642 | 0.714 | 1790 | 0 | 1.46 | 0.462 | 24.7 | 0.0595 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 13.2 | 0.373 | 0.277 | 0.350 | 0.0556 | 0.919 | 1.78 | 1.83 |
| 1 | 32.1 | 0.375 | 0.352 | 0.273 | 0.0264 | 0.933 | 2.45 | 1.99 |
| 2 | 89.0 | 0.498 | 0.331 | 0.170 | 0.0194 | 0.950 | 3.00 | 2.54 |
| 3 | 58.3 | 0.558 | 0.281 | 0.161 | 0.0197 | 1.13 | 3.66 | 2.76 |
| 4 | 29.5 | 0.430 | 0.247 | 0.323 | 0.0318 | 1.35 | 3.96 | 3.21 |
| 5 | 51.5 | 0.510 | 0.219 | 0.271 | 0.0364 | 1.48 | 4.16 | 3.46 |
| 6 | 73.4 | 0.562 | 0.201 | 0.237 | 0.0479 | 1.65 | 4.12 | 3.52 |
| 7 | 53.7 | 0.626 | 0.229 | 0.144 | 0.0282 | 1.56 | 4.17 | 3.61 |
| 8 | 46.0 | 0.669 | 0.210 | 0.121 | 0.0415 | 1.61 | 4.12 | 3.63 |
| 9 | 33.5 | 0.640 | 0.215 | 0.146 | 0.0367 | 1.45 | 4.02 | 3.61 |
| 10 | 24.7 | 0.612 | 0.221 | 0.168 | 0.0442 | 1.34 | 4.08 | 3.58 |
| 11 | 25.6 | 0.594 | 0.229 | 0.177 | 0.0449 | 1.41 | 4.03 | 3.59 |
| 12 | 26.5 | 0.592 | 0.217 | 0.190 | 0.0434 | 1.42 | 4.04 | 3.60 |
| 13 | 24.3 | 0.599 | 0.239 | 0.162 | 0.0366 | 1.43 | 3.93 | 3.61 |
| 14 | 21.0 | 0.591 | 0.243 | 0.166 | 0.0369 | 1.39 | 4.01 | 3.61 |
| 15 | 18.6 | 0.595 | 0.261 | 0.143 | 0.0370 | 1.40 | 3.99 | 3.63 |
| 16 | 13.9 | 0.522 | 0.239 | 0.239 | 0.0308 | 1.28 | 3.93 | 3.68 |
| 17 | 11.2 | 0.528 | 0.277 | 0.195 | 0.0347 | 1.24 | 3.86 | 3.75 |
| 18 | 12.9 | 0.586 | 0.267 | 0.147 | 0.0313 | 1.25 | 3.88 | 3.78 |
| 19 | 16.5 | 0.558 | 0.216 | 0.226 | 0.0281 | 1.27 | 4.02 | 3.83 |
| 20 | 22.4 | 0.643 | 0.211 | 0.146 | 0.0282 | 1.39 | 4.26 | 3.85 |
| 21 | 24.3 | 0.698 | 0.199 | 0.103 | 0.0336 | 1.40 | 4.34 | 3.89 |
| 22 | 27.0 | 0.704 | 0.148 | 0.148 | 0.0398 | 1.33 | 4.44 | 4.03 |
| 23 | 31.6 | 0.689 | 0.114 | 0.198 | 0.0412 | 1.40 | 4.50 | 4.11 |
| 24 | 41.8 | 0.655 | 0.0894 | 0.255 | 0.0300 | 1.52 | 4.49 | 4.17 |
| 25 | 64.7 | 0.725 | 0.0816 | 0.193 | 0.0257 | 1.75 | 4.63 | 4.23 |
| 26 | 86.7 | 0.713 | 0.0699 | 0.217 | 0.0214 | 1.87 | 4.73 | 4.27 |
| 27 | 87.6 | 0.725 | 0.0634 | 0.212 | 0.0242 | 1.88 | 4.67 | 4.33 |
| 28 | 74.0 | 0.708 | 0.0528 | 0.239 | 0.0253 | 1.80 | 4.72 | 4.38 |
| 29 | 116 | 0.677 | 0.0427 | 0.280 | 0.0171 | 1.98 | 4.53 | 4.45 |
| 30 | 136 | 0.641 | 0.0348 | 0.324 | 0.0151 | 2.05 | 4.80 | 4.45 |
| 31 | 137 | 0.649 | 0.0308 | 0.320 | 0.0178 | 2.09 | 4.60 | 4.50 |
| 32 | 97.4 | 0.676 | 0.0315 | 0.293 | 0.0250 | 1.98 | 4.79 | 4.58 |
| 33 | 74.2 | 0.588 | 0.0265 | 0.385 | 0.0255 | 1.85 | 4.53 | 4.64 |
| 34 | 45.6 | 0.306 | 0.0166 | 0.677 | 0.0694 | 1.42 | 4.29 | 4.62 |
| 35 | 44.3 | 0.455 | 0.00874 | 0.537 | 0.0722 | 0.406 | 2.92 | 4.44 |

## h. Anomalies

- the mask needs a scale of 0.881 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.499
- the probe took 2760 of 25800 seconds, over the 10% allowed
