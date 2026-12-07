# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 3793 against K 4608, -17.7%)
- NaN or spike: yes (0 non-finite values, 20 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.64% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.511 against train_kl_window_mean 0.598 over the last 10% of steps (-14.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.568 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.490 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.506 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3793 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 750: spike: one training batch at 3.36 nats against a mean of 1.01 before it
- step 800: selection numbers at 90% of their final movement
- step 850: output_share_from_bypass at 90% of its final value
- step 2150: bypass matrix at 90% of its final norm
- step 2200: re-mixing matrix at 90% of its final change
- step 2550: spike: one training batch at 3.53 nats against a mean of 0.706 before it
- step 3500: spike: one training batch at 2.00 nats against a mean of 0.633 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4650: best validation_kl on the probe batch: 0.503 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.308 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.69 | - | 4640 | - | 0 | 0.535 | 0 | 0 |
| 10 | 3.23 | 4.47 | 9150 | 1.42 | 0.000730 | 0.458 | 0.192 | 0.00378 |
| 20 | 0.974 | 1.74 | 11300 | 3.36 | 0.00276 | 0.385 | 0.523 | 0.00737 |
| 40 | 0.595 | 0.740 | 12900 | 7.15 | 0.0198 | 0.344 | 1.07 | 0.00991 |
| 60 | 0.577 | 0.644 | 11400 | 10.0 | 0.0629 | 0.383 | 1.59 | 0.0123 |
| 120 | 0.621 | 0.674 | 8090 | 15.9 | 0.280 | 0.470 | 3.71 | 0.0181 |
| 220 | 0.640 | 0.746 | 5840 | 20.5 | 0.591 | 0.509 | 6.50 | 0.0250 |
| 420 | 0.689 | 0.792 | 4500 | 22.0 | 0.967 | 0.503 | 9.98 | 0.0317 |
| 800 | 0.846 | 0.901 | 4270 | 20.9 | 1.24 | 0.501 | 15.4 | 0.0430 |
| 1450 | 0.812 | 0.856 | 4490 | 16.2 | 1.32 | 0.507 | 20.1 | 0.0482 |
| 2700 | 0.659 | 0.753 | 4110 | 6.71 | 1.39 | 0.494 | 25.0 | 0.0522 |
| 5000 | 0.506 | 0.591 | 3790 | 0 | 1.37 | 0.477 | 25.9 | 0.0505 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 26.9 | 0.327 | 0.380 | 0.292 | 0.0736 | 0.950 | 3.37 | 3.65 |
| 1 | 95.4 | 0.379 | 0.374 | 0.247 | 0.0298 | 1.06 | 4.21 | 3.18 |
| 2 | 190 | 0.504 | 0.334 | 0.162 | 0.0348 | 1.05 | 4.02 | 3.29 |
| 3 | 125 | 0.560 | 0.287 | 0.153 | 0.0238 | 1.30 | 4.26 | 3.31 |
| 4 | 47.7 | 0.434 | 0.244 | 0.322 | 0.0352 | 1.42 | 4.35 | 3.45 |
| 5 | 72.1 | 0.506 | 0.205 | 0.289 | 0.0336 | 1.40 | 4.27 | 3.56 |
| 6 | 89.8 | 0.553 | 0.199 | 0.248 | 0.0438 | 1.53 | 4.07 | 3.64 |
| 7 | 68.6 | 0.618 | 0.228 | 0.155 | 0.0268 | 1.44 | 4.10 | 3.71 |
| 8 | 66.4 | 0.657 | 0.210 | 0.133 | 0.0400 | 1.40 | 4.12 | 3.71 |
| 9 | 57.5 | 0.636 | 0.212 | 0.153 | 0.0319 | 1.25 | 4.12 | 3.69 |
| 10 | 44.3 | 0.615 | 0.214 | 0.171 | 0.0372 | 1.15 | 4.21 | 3.64 |
| 11 | 44.1 | 0.600 | 0.220 | 0.180 | 0.0385 | 1.19 | 4.06 | 3.63 |
| 12 | 47.5 | 0.603 | 0.205 | 0.192 | 0.0406 | 1.22 | 4.17 | 3.63 |
| 13 | 45.2 | 0.614 | 0.224 | 0.162 | 0.0349 | 1.23 | 4.08 | 3.64 |
| 14 | 40.5 | 0.609 | 0.228 | 0.163 | 0.0352 | 1.20 | 4.10 | 3.65 |
| 15 | 39.2 | 0.626 | 0.240 | 0.135 | 0.0331 | 1.25 | 4.16 | 3.67 |
| 16 | 33.9 | 0.562 | 0.216 | 0.222 | 0.0277 | 1.19 | 4.10 | 3.72 |
| 17 | 33.3 | 0.587 | 0.243 | 0.169 | 0.0291 | 1.20 | 4.13 | 3.79 |
| 18 | 38.6 | 0.641 | 0.234 | 0.125 | 0.0294 | 1.21 | 4.20 | 3.84 |
| 19 | 47.2 | 0.609 | 0.193 | 0.199 | 0.0261 | 1.23 | 4.24 | 3.91 |
| 20 | 55.0 | 0.678 | 0.191 | 0.130 | 0.0242 | 1.30 | 4.40 | 3.93 |
| 21 | 62.7 | 0.734 | 0.178 | 0.0881 | 0.0285 | 1.32 | 4.47 | 3.99 |
| 22 | 66.7 | 0.731 | 0.138 | 0.131 | 0.0346 | 1.27 | 4.57 | 4.11 |
| 23 | 75.0 | 0.714 | 0.104 | 0.182 | 0.0338 | 1.35 | 4.66 | 4.19 |
| 24 | 105 | 0.693 | 0.0805 | 0.227 | 0.0242 | 1.50 | 4.58 | 4.24 |
| 25 | 141 | 0.755 | 0.0722 | 0.173 | 0.0210 | 1.63 | 4.66 | 4.28 |
| 26 | 184 | 0.738 | 0.0629 | 0.199 | 0.0159 | 1.65 | 4.70 | 4.32 |
| 27 | 195 | 0.754 | 0.0563 | 0.190 | 0.0155 | 1.69 | 4.74 | 4.36 |
| 28 | 177 | 0.740 | 0.0441 | 0.215 | 0.0187 | 1.71 | 4.72 | 4.40 |
| 29 | 243 | 0.708 | 0.0360 | 0.256 | 0.0118 | 1.67 | 4.72 | 4.42 |
| 30 | 278 | 0.671 | 0.0299 | 0.299 | 0.0114 | 1.76 | 4.78 | 4.45 |
| 31 | 302 | 0.683 | 0.0255 | 0.291 | 0.0131 | 1.84 | 4.75 | 4.49 |
| 32 | 239 | 0.714 | 0.0259 | 0.260 | 0.0144 | 1.90 | 4.80 | 4.56 |
| 33 | 201 | 0.648 | 0.0214 | 0.331 | 0.0173 | 1.84 | 4.66 | 4.60 |
| 34 | 125 | 0.370 | 0.0145 | 0.616 | 0.0487 | 1.45 | 4.40 | 4.55 |
| 35 | 91.8 | 0.608 | 0.00581 | 0.387 | 0.0510 | 0.618 | 3.18 | 4.40 |

## h. Anomalies

- the mask needs a scale of 0.895 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.498
- the probe took 2710 of 25200 seconds, over the 10% allowed
