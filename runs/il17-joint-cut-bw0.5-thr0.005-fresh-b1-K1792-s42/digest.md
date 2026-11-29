# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 0.0001
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 1697 against K 1792, -5.3%)
- NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.75% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.455 against train_kl_window_mean 0.504 over the last 10% of steps (-9.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.499 | 0.548 [-8.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.442 | 0.510 [-13.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.450 | 0.510 [-11.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1697 | 1792 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 950: selection numbers at 90% of their final movement
- step 1700: spike: one training batch at 2.40 nats against a mean of 0.656 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 1850: spike: one training batch at 2.59 nats against a mean of 0.837 before it
- step 2150: spike: one training batch at 2.44 nats against a mean of 0.686 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 4950: best validation_kl on the probe batch: 0.447 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0257) from here on
- step 5000: kept set never stops changing (final rate 0.294 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000124)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.710 | 0 | 0 |
| 10 | 3.26 | 4.23 | 2070 | 0.253 | 0.000742 | 0.689 | 0.260 | 0.00154 |
| 20 | 1.84 | 2.36 | 2870 | 1.53 | 0.00210 | 0.569 | 0.633 | 0.00318 |
| 40 | 0.881 | 1.11 | 3440 | 3.42 | 0.00766 | 0.490 | 1.28 | 0.00549 |
| 60 | 0.700 | 0.864 | 3480 | 5.58 | 0.0277 | 0.489 | 1.82 | 0.00617 |
| 120 | 0.645 | 0.705 | 2520 | 9.52 | 0.194 | 0.594 | 3.81 | 0.00825 |
| 220 | 0.697 | 0.799 | 1710 | 10.6 | 0.438 | 0.612 | 6.54 | 0.0112 |
| 420 | 0.738 | 0.780 | 1600 | 9.63 | 0.529 | 0.608 | 10.7 | 0.0143 |
| 800 | 0.634 | 0.706 | 1640 | 7.10 | 0.589 | 0.604 | 15.8 | 0.0171 |
| 1450 | 0.584 | 0.663 | 1650 | 2.91 | 0.644 | 0.608 | 21.7 | 0.0200 |
| 2700 | 0.548 | 0.612 | 1750 | 0.0649 | 0.690 | 0.613 | 28.4 | 0.0242 |
| 5000 | 0.450 | 0.498 | 1700 | 0.0257 | 0.658 | 0.587 | 29.8 | 0.0247 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 32.5 | 0.553 | 0.210 | 0.237 | 0.0732 | 0.351 | 1.58 | 1.56 |
| 1 | 37.7 | 0.446 | 0.227 | 0.327 | 0.0578 | 0.449 | 3.37 | 2.95 |
| 2 | 37.7 | 0.518 | 0.293 | 0.189 | 0.0807 | 0.633 | 5.53 | 4.46 |
| 3 | 37.2 | 0.504 | 0.223 | 0.274 | 0.0766 | 0.664 | 5.52 | 4.56 |
| 4 | 40.0 | 0.617 | 0.223 | 0.160 | 0.0791 | 0.709 | 5.64 | 4.47 |
| 5 | 53.4 | 0.667 | 0.207 | 0.126 | 0.0710 | 0.727 | 5.43 | 4.36 |
| 6 | 59.9 | 0.699 | 0.192 | 0.109 | 0.0720 | 0.754 | 5.71 | 4.40 |
| 7 | 47.9 | 0.684 | 0.189 | 0.127 | 0.0564 | 0.726 | 5.65 | 4.41 |
| 8 | 50.0 | 0.702 | 0.176 | 0.123 | 0.0544 | 0.739 | 5.85 | 4.36 |
| 9 | 42.1 | 0.674 | 0.152 | 0.173 | 0.0526 | 0.628 | 5.31 | 4.43 |
| 10 | 42.4 | 0.598 | 0.121 | 0.281 | 0.0535 | 0.567 | 5.31 | 4.61 |
| 11 | 37.6 | 0.684 | 0.140 | 0.176 | 0.0492 | 0.600 | 5.40 | 4.76 |
| 12 | 36.5 | 0.699 | 0.142 | 0.160 | 0.0399 | 0.607 | 5.43 | 4.82 |
| 13 | 38.2 | 0.706 | 0.136 | 0.158 | 0.0348 | 0.641 | 5.51 | 4.90 |
| 14 | 44.1 | 0.733 | 0.121 | 0.146 | 0.0331 | 0.629 | 5.53 | 4.99 |
| 15 | 45.4 | 0.699 | 0.111 | 0.190 | 0.0344 | 0.580 | 5.45 | 5.24 |
| 16 | 71.2 | 0.781 | 0.0661 | 0.153 | 0.0589 | 0.402 | 5.83 | 5.47 |
| 17 | 55.2 | 0.743 | 0.0531 | 0.204 | 0.0318 | 0.561 | 5.86 | 5.46 |
| 18 | 62.1 | 0.753 | 0.0446 | 0.202 | 0.0311 | 0.545 | 5.77 | 5.53 |
| 19 | 65.7 | 0.768 | 0.0315 | 0.201 | 0.0359 | 0.423 | 5.83 | 5.65 |
| 20 | 67.0 | 0.710 | 0.0259 | 0.264 | 0.0251 | 0.545 | 6.30 | 6.40 |
| 21 | 72.7 | 0.719 | 0.0203 | 0.261 | 0.0216 | 0.642 | 6.47 | 6.47 |
| 22 | 87.4 | 0.685 | 0.0169 | 0.298 | 0.0156 | 0.891 | 6.60 | 6.63 |
| 23 | 102 | 0.683 | 0.0155 | 0.301 | 0.0112 | 1.06 | 6.76 | 6.58 |
| 24 | 108 | 0.599 | 0.0113 | 0.390 | 0.0128 | 1.08 | 6.49 | 6.60 |
| 25 | 121 | 0.593 | 0.0102 | 0.397 | 0.0145 | 1.02 | 6.61 | 6.73 |
| 26 | 113 | 0.451 | 0.00867 | 0.540 | 0.0331 | 0.852 | 6.12 | 6.73 |
| 27 | 89.2 | 0.418 | 0.00376 | 0.579 | 0.0846 | 0.387 | 4.28 | 6.39 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
