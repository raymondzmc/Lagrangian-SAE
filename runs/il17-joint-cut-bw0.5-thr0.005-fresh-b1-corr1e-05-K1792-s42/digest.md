# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr1e-05-K1792-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr1e-05-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 1e-05
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 1e-05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 1753 against K 1792, -2.2%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.529 against train_kl_window_mean 0.531 over the last 10% of steps (-0.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.529 | 0.548 [-3.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.517 | 0.510 [+1.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.515 | 0.510 [+1.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1753 | 1792 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 180: spike: one training batch at 1.95 nats against a mean of 0.948 before it
- step 290: correction_update_to_weight_ratio under 1e-4 from here on
- step 360: selection numbers at 90% of their final movement
- step 1750: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2850: bypass matrix at 90% of its final norm
- step 4950: multiplier within 1% of its final value (0.131) from here on
- step 5000: best validation_kl on the probe batch: 0.515 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.269 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.710 | 0 | 0 |
| 10 | 4.44 | 5.03 | 1610 | 0 | 0.000734 | 0.711 | 0.0279 | 0.000193 |
| 20 | 3.92 | 4.00 | 1760 | 0.378 | 0.00214 | 0.715 | 0.0828 | 0.000594 |
| 40 | 2.61 | 2.72 | 2370 | 1.09 | 0.00666 | 0.639 | 0.245 | 0.00164 |
| 60 | 1.64 | 1.87 | 2660 | 2.40 | 0.0128 | 0.595 | 0.391 | 0.00242 |
| 120 | 0.974 | 1.17 | 2480 | 5.72 | 0.0816 | 0.609 | 0.712 | 0.00404 |
| 220 | 0.936 | 1.12 | 1730 | 7.30 | 0.267 | 0.622 | 1.08 | 0.00591 |
| 420 | 0.814 | 0.922 | 1600 | 6.38 | 0.352 | 0.598 | 1.56 | 0.00761 |
| 800 | 0.702 | 0.757 | 1570 | 3.27 | 0.379 | 0.589 | 2.18 | 0.00903 |
| 1450 | 0.610 | 0.650 | 1730 | 0 | 0.373 | 0.582 | 2.91 | 0.00968 |
| 2700 | 0.548 | 0.565 | 1740 | 0.284 | 0.378 | 0.563 | 3.75 | 0.0105 |
| 5000 | 0.515 | 0.525 | 1750 | 0.131 | 0.378 | 0.548 | 4.14 | 0.0110 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 45.9 | 0.635 | 0.0905 | 0.275 | 0.0933 | 0.172 | 0.253 | 0.262 |
| 1 | 41.2 | 0.435 | 0.108 | 0.457 | 0.0490 | 0.220 | 0.425 | 0.381 |
| 2 | 40.6 | 0.591 | 0.129 | 0.280 | 0.0566 | 0.333 | 0.584 | 0.542 |
| 3 | 36.8 | 0.513 | 0.0994 | 0.388 | 0.0583 | 0.378 | 0.611 | 0.604 |
| 4 | 42.5 | 0.660 | 0.104 | 0.235 | 0.0636 | 0.429 | 0.704 | 0.591 |
| 5 | 52.0 | 0.725 | 0.0964 | 0.179 | 0.0660 | 0.396 | 0.656 | 0.584 |
| 6 | 55.6 | 0.759 | 0.0905 | 0.150 | 0.0579 | 0.411 | 0.701 | 0.604 |
| 7 | 42.9 | 0.739 | 0.0910 | 0.170 | 0.0486 | 0.421 | 0.673 | 0.621 |
| 8 | 46.4 | 0.755 | 0.0837 | 0.161 | 0.0456 | 0.402 | 0.705 | 0.635 |
| 9 | 39.9 | 0.695 | 0.0760 | 0.229 | 0.0428 | 0.309 | 0.676 | 0.664 |
| 10 | 44.5 | 0.577 | 0.0613 | 0.362 | 0.0436 | 0.272 | 0.700 | 0.694 |
| 11 | 36.4 | 0.695 | 0.0731 | 0.232 | 0.0396 | 0.272 | 0.650 | 0.702 |
| 12 | 33.3 | 0.709 | 0.0824 | 0.209 | 0.0335 | 0.289 | 0.664 | 0.728 |
| 13 | 33.7 | 0.709 | 0.0803 | 0.210 | 0.0293 | 0.308 | 0.664 | 0.749 |
| 14 | 39.9 | 0.742 | 0.0713 | 0.187 | 0.0262 | 0.312 | 0.715 | 0.774 |
| 15 | 42.0 | 0.694 | 0.0672 | 0.239 | 0.0271 | 0.297 | 0.780 | 0.853 |
| 16 | 98.2 | 0.806 | 0.0345 | 0.159 | 0.0398 | 0.210 | 0.958 | 0.882 |
| 17 | 62.6 | 0.726 | 0.0259 | 0.248 | 0.0228 | 0.265 | 0.969 | 0.862 |
| 18 | 69.7 | 0.733 | 0.0225 | 0.244 | 0.0213 | 0.265 | 0.927 | 0.898 |
| 19 | 84.0 | 0.741 | 0.0148 | 0.244 | 0.0219 | 0.243 | 0.949 | 0.905 |
| 20 | 80.2 | 0.673 | 0.0115 | 0.315 | 0.0164 | 0.289 | 1.00 | 1.02 |
| 21 | 81.8 | 0.673 | 0.00854 | 0.318 | 0.0128 | 0.356 | 0.994 | 1.02 |
| 22 | 84.1 | 0.633 | 0.00691 | 0.361 | 0.00835 | 0.592 | 0.997 | 1.04 |
| 23 | 94.2 | 0.639 | 0.00598 | 0.355 | 0.00573 | 0.790 | 1.02 | 1.01 |
| 24 | 100 | 0.550 | 0.00432 | 0.445 | 0.00759 | 0.796 | 0.942 | 1.00 |
| 25 | 112 | 0.557 | 0.00348 | 0.440 | 0.00864 | 0.749 | 0.935 | 1.02 |
| 26 | 117 | 0.443 | 0.00229 | 0.554 | 0.0130 | 0.566 | 0.864 | 1.03 |
| 27 | 94.8 | 0.319 | 0.000834 | 0.681 | 0.0150 | 0.252 | 0.554 | 0.967 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
