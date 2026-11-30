# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K3584-s1

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K3584-s1
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: no (active_count 3490 against K 3584, -2.6%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.71% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.334 against train_kl_window_mean 0.357 over the last 10% of steps (-6.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.352 | 0.352 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.336 | 0.336 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.333 | 0.333 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3490 | 3490 | - | - |
| trained numbers (count) | 235110400 | 235110400 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: selection numbers at 90% of their final movement
- step 1900: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3700: spike: one training batch at 0.976 nats against a mean of 0.373 before it
- step 3900: spike: one training batch at 2.73 nats against a mean of 0.360 before it
- step 4350: spike: one training batch at 1.41 nats against a mean of 0.360 before it
- step 4400: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: best validation_kl on the probe batch: 0.326 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0118) from here on
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.76 | - | 3350 | - | 0 | 0.736 | 0 | 0 |
| 10 | 1.83 | 2.53 | 3940 | 0.268 | 0.000861 | 0.724 | 0.0880 | 0.000559 |
| 20 | 1.21 | 1.51 | 4890 | 0.741 | 0.00238 | 0.653 | 0.246 | 0.00134 |
| 40 | 0.745 | 0.869 | 5070 | 1.77 | 0.00611 | 0.644 | 0.519 | 0.00242 |
| 60 | 0.601 | 0.658 | 5310 | 2.79 | 0.0133 | 0.620 | 0.748 | 0.00320 |
| 120 | 0.533 | 0.555 | 4470 | 4.96 | 0.103 | 0.670 | 1.45 | 0.00473 |
| 220 | 0.546 | 0.568 | 3420 | 5.38 | 0.262 | 0.663 | 2.36 | 0.00662 |
| 420 | 0.475 | 0.481 | 3340 | 4.27 | 0.299 | 0.649 | 3.64 | 0.00810 |
| 800 | 0.432 | 0.460 | 3340 | 2.08 | 0.329 | 0.645 | 5.44 | 0.00960 |
| 1450 | 0.411 | 0.425 | 3500 | 0.0892 | 0.319 | 0.640 | 7.53 | 0.0109 |
| 2700 | 0.356 | 0.383 | 3550 | 0 | 0.341 | 0.624 | 9.62 | 0.0122 |
| 5000 | 0.333 | 0.355 | 3490 | 0.0118 | 0.346 | 0.609 | 10.3 | 0.0128 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 83.0 | 0.599 | 0.155 | 0.246 | 0.0569 | 0.184 | 1.14 | 1.10 |
| 1 | 94.4 | 0.480 | 0.134 | 0.386 | 0.0360 | 0.244 | 1.56 | 1.36 |
| 2 | 83.3 | 0.605 | 0.152 | 0.244 | 0.0452 | 0.324 | 1.79 | 1.52 |
| 3 | 78.4 | 0.529 | 0.115 | 0.356 | 0.0510 | 0.358 | 1.77 | 1.56 |
| 4 | 78.0 | 0.651 | 0.128 | 0.221 | 0.0506 | 0.385 | 1.86 | 1.55 |
| 5 | 91.3 | 0.711 | 0.122 | 0.167 | 0.0521 | 0.346 | 1.77 | 1.56 |
| 6 | 97.9 | 0.741 | 0.117 | 0.142 | 0.0487 | 0.370 | 1.88 | 1.59 |
| 7 | 75.5 | 0.723 | 0.118 | 0.159 | 0.0424 | 0.388 | 1.82 | 1.63 |
| 8 | 87.0 | 0.742 | 0.110 | 0.147 | 0.0371 | 0.382 | 1.90 | 1.64 |
| 9 | 86.4 | 0.702 | 0.0933 | 0.205 | 0.0355 | 0.309 | 1.84 | 1.69 |
| 10 | 99.4 | 0.613 | 0.0737 | 0.314 | 0.0344 | 0.259 | 1.85 | 1.74 |
| 11 | 89.4 | 0.725 | 0.0842 | 0.191 | 0.0311 | 0.260 | 1.83 | 1.76 |
| 12 | 87.5 | 0.746 | 0.0884 | 0.166 | 0.0304 | 0.256 | 1.86 | 1.79 |
| 13 | 91.1 | 0.749 | 0.0859 | 0.165 | 0.0241 | 0.286 | 1.89 | 1.83 |
| 14 | 103 | 0.775 | 0.0774 | 0.148 | 0.0207 | 0.275 | 1.94 | 1.86 |
| 15 | 108 | 0.735 | 0.0716 | 0.193 | 0.0217 | 0.252 | 1.97 | 1.96 |
| 16 | 181 | 0.820 | 0.0396 | 0.140 | 0.0241 | 0.170 | 2.12 | 2.03 |
| 17 | 131 | 0.755 | 0.0300 | 0.215 | 0.0163 | 0.235 | 2.20 | 2.01 |
| 18 | 141 | 0.764 | 0.0260 | 0.210 | 0.0160 | 0.240 | 2.18 | 2.07 |
| 19 | 162 | 0.775 | 0.0171 | 0.208 | 0.0160 | 0.200 | 2.15 | 2.08 |
| 20 | 154 | 0.718 | 0.0126 | 0.270 | 0.0113 | 0.265 | 2.21 | 2.14 |
| 21 | 160 | 0.718 | 0.00947 | 0.272 | 0.00873 | 0.337 | 2.24 | 2.14 |
| 22 | 167 | 0.677 | 0.00760 | 0.315 | 0.00567 | 0.538 | 2.23 | 2.15 |
| 23 | 179 | 0.688 | 0.00691 | 0.305 | 0.00365 | 0.691 | 2.28 | 2.13 |
| 24 | 188 | 0.607 | 0.00491 | 0.388 | 0.00501 | 0.692 | 2.21 | 2.11 |
| 25 | 210 | 0.620 | 0.00407 | 0.376 | 0.00542 | 0.637 | 2.18 | 2.13 |
| 26 | 215 | 0.502 | 0.00304 | 0.495 | 0.00926 | 0.492 | 2.02 | 2.13 |
| 27 | 169 | 0.410 | 0.00103 | 0.589 | 0.0112 | 0.307 | 1.43 | 2.05 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
