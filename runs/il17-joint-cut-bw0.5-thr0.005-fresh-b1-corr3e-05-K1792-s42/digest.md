# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 3e-05
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 1762 against K 1792, -1.7%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.49% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.444 against train_kl_window_mean 0.477 over the last 10% of steps (-7.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.473 | 0.548 [-13.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.436 | 0.510 [-14.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.437 | 0.510 [-14.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1762 | 1792 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 310: selection numbers at 90% of their final movement
- step 1850: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 3550: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.437 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0796) from here on
- step 5000: kept set never stops changing (final rate 0.286 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.710 | 0 | 0 |
| 10 | 4.20 | 4.83 | 1650 | 0.0248 | 0.000734 | 0.712 | 0.0841 | 0.000565 |
| 20 | 3.11 | 3.49 | 2090 | 0.589 | 0.00211 | 0.682 | 0.220 | 0.00142 |
| 40 | 1.59 | 1.87 | 2750 | 1.91 | 0.00619 | 0.585 | 0.523 | 0.00297 |
| 60 | 1.05 | 1.28 | 2900 | 3.45 | 0.0140 | 0.561 | 0.760 | 0.00396 |
| 120 | 0.793 | 0.819 | 2490 | 7.20 | 0.118 | 0.607 | 1.34 | 0.00555 |
| 220 | 0.800 | 0.911 | 1690 | 8.38 | 0.322 | 0.618 | 2.12 | 0.00770 |
| 420 | 0.721 | 0.788 | 1620 | 7.26 | 0.381 | 0.605 | 3.25 | 0.00950 |
| 800 | 0.648 | 0.681 | 1570 | 3.99 | 0.402 | 0.593 | 4.75 | 0.0113 |
| 1450 | 0.576 | 0.597 | 1700 | 0 | 0.396 | 0.595 | 6.58 | 0.0124 |
| 2700 | 0.487 | 0.517 | 1760 | 0.246 | 0.399 | 0.580 | 8.55 | 0.0134 |
| 5000 | 0.437 | 0.472 | 1760 | 0.0796 | 0.395 | 0.560 | 9.30 | 0.0140 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 40.9 | 0.610 | 0.127 | 0.263 | 0.0787 | 0.207 | 0.535 | 0.508 |
| 1 | 42.4 | 0.443 | 0.142 | 0.415 | 0.0460 | 0.246 | 0.888 | 0.899 |
| 2 | 40.5 | 0.583 | 0.153 | 0.264 | 0.0526 | 0.361 | 1.36 | 1.17 |
| 3 | 37.1 | 0.511 | 0.117 | 0.372 | 0.0588 | 0.399 | 1.47 | 1.30 |
| 4 | 41.9 | 0.648 | 0.127 | 0.225 | 0.0604 | 0.440 | 1.63 | 1.24 |
| 5 | 51.1 | 0.707 | 0.121 | 0.172 | 0.0604 | 0.420 | 1.50 | 1.22 |
| 6 | 56.6 | 0.744 | 0.112 | 0.144 | 0.0565 | 0.429 | 1.57 | 1.23 |
| 7 | 45.0 | 0.726 | 0.111 | 0.162 | 0.0481 | 0.435 | 1.54 | 1.25 |
| 8 | 49.1 | 0.747 | 0.101 | 0.152 | 0.0450 | 0.421 | 1.59 | 1.26 |
| 9 | 41.8 | 0.692 | 0.0892 | 0.218 | 0.0440 | 0.335 | 1.47 | 1.31 |
| 10 | 44.9 | 0.581 | 0.0722 | 0.347 | 0.0448 | 0.293 | 1.47 | 1.35 |
| 11 | 37.7 | 0.691 | 0.0870 | 0.222 | 0.0407 | 0.296 | 1.41 | 1.39 |
| 12 | 35.0 | 0.708 | 0.0922 | 0.199 | 0.0338 | 0.307 | 1.42 | 1.39 |
| 13 | 36.4 | 0.712 | 0.0883 | 0.200 | 0.0289 | 0.331 | 1.45 | 1.44 |
| 14 | 41.9 | 0.741 | 0.0792 | 0.180 | 0.0274 | 0.324 | 1.55 | 1.48 |
| 15 | 42.9 | 0.689 | 0.0782 | 0.233 | 0.0267 | 0.304 | 1.58 | 1.68 |
| 16 | 89.4 | 0.793 | 0.0439 | 0.163 | 0.0441 | 0.201 | 1.96 | 1.88 |
| 17 | 60.2 | 0.723 | 0.0326 | 0.244 | 0.0235 | 0.277 | 2.05 | 1.85 |
| 18 | 67.5 | 0.731 | 0.0282 | 0.241 | 0.0218 | 0.274 | 2.00 | 1.93 |
| 19 | 78.9 | 0.743 | 0.0193 | 0.238 | 0.0226 | 0.236 | 2.05 | 1.97 |
| 20 | 76.2 | 0.679 | 0.0156 | 0.306 | 0.0169 | 0.295 | 2.25 | 2.28 |
| 21 | 78.8 | 0.683 | 0.0121 | 0.305 | 0.0139 | 0.373 | 2.29 | 2.31 |
| 22 | 86.3 | 0.644 | 0.0100 | 0.346 | 0.00917 | 0.616 | 2.33 | 2.39 |
| 23 | 98.0 | 0.652 | 0.00899 | 0.339 | 0.00661 | 0.805 | 2.39 | 2.34 |
| 24 | 106 | 0.567 | 0.00636 | 0.427 | 0.00844 | 0.816 | 2.24 | 2.33 |
| 25 | 119 | 0.573 | 0.00519 | 0.421 | 0.00895 | 0.765 | 2.25 | 2.37 |
| 26 | 121 | 0.450 | 0.00370 | 0.546 | 0.0143 | 0.588 | 2.07 | 2.37 |
| 27 | 95.1 | 0.350 | 0.00129 | 0.648 | 0.0195 | 0.261 | 1.32 | 2.22 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
