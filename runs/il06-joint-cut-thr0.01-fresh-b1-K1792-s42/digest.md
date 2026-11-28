# Digest: il06-joint-cut-thr0.01-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-thr0.01-fresh-b1-K1792-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' rate is 0.01 in place of 0.005
- config diff from the parent:
  - optim.lr: 0.005 -> 0.01

## b. Hypothesis and predictions

**Hypothesis**

The third value of the thresholds' rate (0.002, 0.005, 0.01), the same size of grid as the baseline's rate had. 0.002 was 4.9% worse than 0.005 because the count fell under K; at 154 a layer 0.02 was 3% worse than 0.005.

**Predictions**

- within 4.3% of the rate-0.005 run (0.3581): the optimum is flat between 0.005 and 0.01
- the count ends within 1% of K (no sag at a higher rate)
- if it is more than 4.3% below 0.3581, the rate is raised again before anything is confirmed

## c. Health flags

- reached the count: yes (active_count 1784 against K 1792, -0.5%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.14% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.359 against train_kl_window_mean 0.367 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.368 | 0.430 [-14.5%] | - | 0.358 [+2.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.356 | 0.422 [-15.8%] | - | 0.341 [+4.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.357 | 0.422 [-15.6%] | - | 0.345 [+3.3%] |
| active_count, final step (neurons per token; nearer K is better) | 1784 | 1792 | - | 1776 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.80 nats against a mean of 0.562 before it
- step 1450: selection numbers at 90% of their final movement
- step 1600: spike: one training batch at 1.58 nats against a mean of 0.479 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.20 nats against a mean of 0.430 before it
- step 4250: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.353 nats
- step 5000: multiplier within 1% of its final value (0.118) from here on
- step 5000: kept set never stops changing (final rate 0.215 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.29 | 2.06 | 2450 | 0.393 | 0.00172 | 0.641 | 0.171 | 0.00360 |
| 20 | 1.58 | 1.39 | 2500 | 0.840 | 0.00459 | 0.639 | 0.420 | 0.00832 |
| 40 | 0.810 | 0.867 | 2510 | 1.63 | 0.0128 | 0.642 | 0.856 | 0.0142 |
| 60 | 0.708 | 0.725 | 2300 | 2.26 | 0.0339 | 0.669 | 1.23 | 0.0172 |
| 120 | 0.686 | 0.710 | 1710 | 2.52 | 0.165 | 0.651 | 2.65 | 0.0243 |
| 220 | 0.621 | 0.629 | 1740 | 2.13 | 0.180 | 0.638 | 4.36 | 0.0307 |
| 420 | 0.551 | 0.559 | 1750 | 1.67 | 0.226 | 0.620 | 6.56 | 0.0367 |
| 800 | 0.503 | 0.562 | 1740 | 0.821 | 0.293 | 0.593 | 9.60 | 0.0449 |
| 1450 | 0.492 | 0.500 | 1780 | 0.258 | 0.358 | 0.568 | 13.2 | 0.0539 |
| 2700 | 0.429 | 0.449 | 1790 | 0.181 | 0.404 | 0.541 | 16.5 | 0.0624 |
| 5000 | 0.357 | 0.367 | 1780 | 0.118 | 0.395 | 0.504 | 17.5 | 0.0652 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 54.0 | 0.486 | 0.305 | 0.209 | 0.0869 | 0.218 | 2.12 | 1.73 |
| 1 | 34.1 | 0.416 | 0.312 | 0.272 | 0.0757 | 0.411 | 2.91 | 2.38 |
| 2 | 32.5 | 0.432 | 0.323 | 0.246 | 0.0830 | 0.453 | 3.24 | 2.66 |
| 3 | 30.4 | 0.518 | 0.267 | 0.216 | 0.0752 | 0.480 | 3.29 | 2.72 |
| 4 | 32.5 | 0.587 | 0.261 | 0.152 | 0.0721 | 0.534 | 3.27 | 2.76 |
| 5 | 38.1 | 0.581 | 0.265 | 0.154 | 0.0652 | 0.508 | 3.26 | 2.71 |
| 6 | 40.8 | 0.635 | 0.256 | 0.109 | 0.0621 | 0.505 | 3.43 | 2.78 |
| 7 | 35.5 | 0.620 | 0.245 | 0.136 | 0.0461 | 0.523 | 3.38 | 2.82 |
| 8 | 35.1 | 0.617 | 0.246 | 0.137 | 0.0417 | 0.500 | 3.44 | 2.82 |
| 9 | 32.8 | 0.598 | 0.228 | 0.174 | 0.0412 | 0.385 | 3.26 | 2.87 |
| 10 | 36.5 | 0.539 | 0.211 | 0.249 | 0.0410 | 0.332 | 3.19 | 2.97 |
| 11 | 31.6 | 0.578 | 0.235 | 0.187 | 0.0376 | 0.338 | 3.21 | 3.01 |
| 12 | 30.3 | 0.573 | 0.232 | 0.195 | 0.0338 | 0.343 | 3.22 | 3.05 |
| 13 | 28.6 | 0.584 | 0.232 | 0.184 | 0.0293 | 0.402 | 3.28 | 3.16 |
| 14 | 36.6 | 0.607 | 0.214 | 0.179 | 0.0308 | 0.379 | 3.32 | 3.21 |
| 15 | 41.8 | 0.575 | 0.194 | 0.231 | 0.0376 | 0.335 | 3.32 | 3.33 |
| 16 | 95.6 | 0.701 | 0.133 | 0.166 | 0.0386 | 0.253 | 3.37 | 3.49 |
| 17 | 66.3 | 0.695 | 0.116 | 0.189 | 0.0319 | 0.292 | 3.65 | 3.57 |
| 18 | 85.2 | 0.703 | 0.107 | 0.190 | 0.0304 | 0.271 | 3.62 | 3.69 |
| 19 | 120 | 0.713 | 0.0817 | 0.205 | 0.0304 | 0.301 | 3.49 | 3.79 |
| 20 | 111 | 0.686 | 0.0679 | 0.246 | 0.0258 | 0.263 | 3.43 | 3.81 |
| 21 | 111 | 0.671 | 0.0488 | 0.280 | 0.0214 | 0.264 | 3.37 | 3.81 |
| 22 | 88.5 | 0.633 | 0.0439 | 0.323 | 0.0171 | 0.383 | 3.42 | 3.74 |
| 23 | 85.0 | 0.653 | 0.0407 | 0.306 | 0.0145 | 0.557 | 3.51 | 3.69 |
| 24 | 92.4 | 0.599 | 0.0314 | 0.370 | 0.0132 | 0.631 | 3.51 | 3.71 |
| 25 | 111 | 0.615 | 0.0324 | 0.352 | 0.0133 | 0.586 | 3.55 | 3.81 |
| 26 | 140 | 0.624 | 0.0288 | 0.347 | 0.0195 | 0.327 | 3.39 | 3.90 |
| 27 | 107 | 0.432 | 0.0127 | 0.555 | 0.0346 | 0.291 | 2.53 | 3.80 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.497
