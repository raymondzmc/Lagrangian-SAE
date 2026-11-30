# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: 35dfd41e12
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 1787 against K 1792, -0.3%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.46% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.355 against train_kl_window_mean 0.359 over the last 10% of steps (-1.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.361 | 0.361 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.358 | 0.358 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.352 | 0.352 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1787 | 1787 | - | - |
| trained numbers (count) | 58834944 | 58834944 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 430: spike: one training batch at 1.28 nats against a mean of 0.598 before it
- step 850: spike: one training batch at 2.04 nats against a mean of 0.561 before it
- step 950: selection numbers at 90% of their final movement
- step 950: spike: one training batch at 1.28 nats against a mean of 0.586 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 4800: active_count within 1% of K from here on
- step 4850: best validation_kl on the probe batch: 0.348 nats
- step 5000: multiplier within 1% of its final value (0.0580) from here on
- step 5000: kept set never stops changing (final rate 0.224 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000107)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.28 | 2.07 | 2440 | 0.391 | 0.000962 | 0.643 | 0.172 | 0.00362 |
| 20 | 1.60 | 1.39 | 2500 | 0.837 | 0.00251 | 0.639 | 0.422 | 0.00832 |
| 40 | 0.821 | 0.860 | 2550 | 1.65 | 0.00745 | 0.635 | 0.859 | 0.0141 |
| 60 | 0.702 | 0.723 | 2370 | 2.34 | 0.0231 | 0.660 | 1.23 | 0.0171 |
| 120 | 0.678 | 0.691 | 1810 | 3.12 | 0.146 | 0.666 | 2.66 | 0.0242 |
| 220 | 0.629 | 0.633 | 1750 | 2.71 | 0.179 | 0.655 | 4.36 | 0.0308 |
| 420 | 0.596 | 0.598 | 1800 | 2.34 | 0.231 | 0.652 | 6.77 | 0.0379 |
| 800 | 0.497 | 0.561 | 1740 | 1.26 | 0.280 | 0.623 | 9.79 | 0.0456 |
| 1450 | 0.484 | 0.501 | 1760 | 0.264 | 0.319 | 0.599 | 13.2 | 0.0539 |
| 2700 | 0.414 | 0.439 | 1780 | 0.0937 | 0.345 | 0.571 | 16.3 | 0.0613 |
| 5000 | 0.352 | 0.360 | 1790 | 0.0580 | 0.329 | 0.532 | 17.1 | 0.0641 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 52.3 | 0.492 | 0.296 | 0.212 | 0.0848 | 0.151 | 2.05 | 1.65 |
| 1 | 35.7 | 0.422 | 0.301 | 0.277 | 0.0723 | 0.341 | 2.80 | 2.31 |
| 2 | 34.0 | 0.439 | 0.314 | 0.247 | 0.0782 | 0.392 | 3.16 | 2.58 |
| 3 | 32.9 | 0.526 | 0.260 | 0.214 | 0.0726 | 0.408 | 3.22 | 2.64 |
| 4 | 34.8 | 0.590 | 0.258 | 0.152 | 0.0717 | 0.462 | 3.20 | 2.67 |
| 5 | 39.6 | 0.584 | 0.262 | 0.154 | 0.0664 | 0.436 | 3.21 | 2.62 |
| 6 | 41.8 | 0.637 | 0.255 | 0.109 | 0.0619 | 0.446 | 3.36 | 2.69 |
| 7 | 37.1 | 0.624 | 0.241 | 0.135 | 0.0454 | 0.458 | 3.32 | 2.73 |
| 8 | 36.3 | 0.621 | 0.241 | 0.137 | 0.0409 | 0.440 | 3.37 | 2.72 |
| 9 | 33.9 | 0.601 | 0.225 | 0.174 | 0.0409 | 0.325 | 3.19 | 2.77 |
| 10 | 35.7 | 0.539 | 0.210 | 0.250 | 0.0398 | 0.264 | 3.12 | 2.87 |
| 11 | 31.3 | 0.582 | 0.231 | 0.187 | 0.0359 | 0.266 | 3.19 | 2.92 |
| 12 | 30.0 | 0.575 | 0.229 | 0.196 | 0.0325 | 0.273 | 3.20 | 2.96 |
| 13 | 29.7 | 0.586 | 0.227 | 0.187 | 0.0288 | 0.326 | 3.25 | 3.06 |
| 14 | 36.9 | 0.608 | 0.211 | 0.181 | 0.0297 | 0.298 | 3.28 | 3.12 |
| 15 | 41.3 | 0.577 | 0.191 | 0.232 | 0.0356 | 0.258 | 3.27 | 3.23 |
| 16 | 90.3 | 0.698 | 0.132 | 0.170 | 0.0371 | 0.188 | 3.27 | 3.39 |
| 17 | 63.8 | 0.694 | 0.114 | 0.192 | 0.0308 | 0.220 | 3.51 | 3.46 |
| 18 | 81.8 | 0.702 | 0.107 | 0.192 | 0.0297 | 0.205 | 3.52 | 3.60 |
| 19 | 114 | 0.711 | 0.0818 | 0.207 | 0.0301 | 0.259 | 3.41 | 3.72 |
| 20 | 106 | 0.683 | 0.0677 | 0.250 | 0.0251 | 0.210 | 3.38 | 3.75 |
| 21 | 106 | 0.668 | 0.0489 | 0.283 | 0.0210 | 0.201 | 3.33 | 3.76 |
| 22 | 89.8 | 0.631 | 0.0432 | 0.326 | 0.0163 | 0.319 | 3.38 | 3.68 |
| 23 | 89.8 | 0.653 | 0.0396 | 0.307 | 0.0141 | 0.486 | 3.48 | 3.63 |
| 24 | 98.8 | 0.600 | 0.0309 | 0.369 | 0.0125 | 0.549 | 3.48 | 3.65 |
| 25 | 117 | 0.616 | 0.0318 | 0.352 | 0.0126 | 0.521 | 3.52 | 3.74 |
| 26 | 141 | 0.623 | 0.0279 | 0.350 | 0.0187 | 0.276 | 3.36 | 3.85 |
| 27 | 105 | 0.433 | 0.0125 | 0.555 | 0.0324 | 0.224 | 2.48 | 3.77 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
