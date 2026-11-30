# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s1

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s1
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 1791 against K 1792, -0.1%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.24% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.357 against train_kl_window_mean 0.363 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.363 | 0.363 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.360 | 0.360 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.360 | 0.360 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1791 | 1791 | - | - |
| trained numbers (count) | 58834944 | 58834944 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1450: spike: one training batch at 1.34 nats against a mean of 0.494 before it
- step 1500: selection numbers at 90% of their final movement
- step 1650: spike: one training batch at 1.33 nats against a mean of 0.503 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2300: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.63 nats against a mean of 0.415 before it
- step 4500: best validation_kl on the probe batch: 0.354 nats
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.106) from here on
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.11 | - | 1930 | - | 0 | 0.669 | 0 | 0 |
| 10 | 2.17 | 2.25 | 2270 | 0.303 | 0.000927 | 0.668 | 0.152 | 0.00325 |
| 20 | 1.21 | 1.48 | 2270 | 0.697 | 0.00243 | 0.683 | 0.383 | 0.00776 |
| 40 | 0.830 | 0.880 | 2390 | 1.39 | 0.00636 | 0.665 | 0.782 | 0.0136 |
| 60 | 0.732 | 0.756 | 2310 | 2.05 | 0.0169 | 0.678 | 1.10 | 0.0161 |
| 120 | 0.707 | 0.704 | 1750 | 2.59 | 0.114 | 0.676 | 2.38 | 0.0232 |
| 220 | 0.618 | 0.646 | 1750 | 2.31 | 0.146 | 0.662 | 3.91 | 0.0283 |
| 420 | 0.561 | 0.609 | 1750 | 1.89 | 0.179 | 0.648 | 6.05 | 0.0345 |
| 800 | 0.510 | 0.529 | 1780 | 0.853 | 0.212 | 0.633 | 8.84 | 0.0424 |
| 1450 | 0.539 | 0.570 | 1850 | 0.507 | 0.262 | 0.618 | 12.3 | 0.0520 |
| 2700 | 0.415 | 0.408 | 1790 | 0.112 | 0.301 | 0.573 | 15.5 | 0.0596 |
| 5000 | 0.360 | 0.366 | 1790 | 0.106 | 0.296 | 0.537 | 16.6 | 0.0627 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 51.8 | 0.478 | 0.316 | 0.206 | 0.0794 | 0.133 | 2.17 | 1.80 |
| 1 | 36.6 | 0.426 | 0.290 | 0.284 | 0.0724 | 0.308 | 2.72 | 2.14 |
| 2 | 35.6 | 0.441 | 0.295 | 0.264 | 0.0767 | 0.347 | 2.92 | 2.32 |
| 3 | 32.1 | 0.523 | 0.256 | 0.221 | 0.0710 | 0.378 | 2.93 | 2.46 |
| 4 | 34.6 | 0.592 | 0.252 | 0.156 | 0.0665 | 0.420 | 3.10 | 2.46 |
| 5 | 39.5 | 0.588 | 0.257 | 0.155 | 0.0649 | 0.392 | 3.01 | 2.42 |
| 6 | 42.6 | 0.644 | 0.246 | 0.110 | 0.0592 | 0.400 | 3.22 | 2.48 |
| 7 | 37.5 | 0.630 | 0.234 | 0.136 | 0.0428 | 0.415 | 3.16 | 2.52 |
| 8 | 37.2 | 0.627 | 0.236 | 0.137 | 0.0391 | 0.396 | 3.23 | 2.52 |
| 9 | 34.4 | 0.604 | 0.218 | 0.178 | 0.0394 | 0.292 | 3.03 | 2.57 |
| 10 | 37.6 | 0.546 | 0.202 | 0.252 | 0.0388 | 0.234 | 2.94 | 2.67 |
| 11 | 33.5 | 0.591 | 0.224 | 0.185 | 0.0359 | 0.233 | 2.95 | 2.73 |
| 12 | 31.2 | 0.578 | 0.224 | 0.198 | 0.0318 | 0.237 | 2.96 | 2.77 |
| 13 | 31.4 | 0.594 | 0.220 | 0.186 | 0.0279 | 0.288 | 3.04 | 2.87 |
| 14 | 37.9 | 0.613 | 0.207 | 0.181 | 0.0290 | 0.263 | 3.06 | 2.93 |
| 15 | 42.1 | 0.580 | 0.188 | 0.231 | 0.0337 | 0.231 | 3.05 | 3.08 |
| 16 | 90.9 | 0.699 | 0.130 | 0.170 | 0.0369 | 0.185 | 3.15 | 3.25 |
| 17 | 66.2 | 0.698 | 0.113 | 0.190 | 0.0290 | 0.205 | 3.46 | 3.33 |
| 18 | 82.8 | 0.704 | 0.105 | 0.190 | 0.0285 | 0.198 | 3.47 | 3.47 |
| 19 | 116 | 0.713 | 0.0796 | 0.208 | 0.0291 | 0.261 | 3.32 | 3.58 |
| 20 | 107 | 0.683 | 0.0660 | 0.251 | 0.0241 | 0.209 | 3.34 | 3.62 |
| 21 | 107 | 0.669 | 0.0479 | 0.283 | 0.0205 | 0.207 | 3.30 | 3.65 |
| 22 | 89.0 | 0.628 | 0.0424 | 0.330 | 0.0163 | 0.289 | 3.37 | 3.60 |
| 23 | 87.9 | 0.654 | 0.0394 | 0.307 | 0.0149 | 0.437 | 3.47 | 3.56 |
| 24 | 95.4 | 0.597 | 0.0303 | 0.373 | 0.0126 | 0.481 | 3.46 | 3.57 |
| 25 | 112 | 0.616 | 0.0315 | 0.352 | 0.0127 | 0.434 | 3.52 | 3.68 |
| 26 | 138 | 0.622 | 0.0275 | 0.350 | 0.0182 | 0.217 | 3.35 | 3.80 |
| 27 | 103 | 0.430 | 0.0124 | 0.558 | 0.0321 | 0.214 | 2.46 | 3.73 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
