# Digest: il06-joint-cut-thr0.005-fresh-b1-K1792-s0

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K1792-s0
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Confirmation of round 3's kept change at the main setting. At seed 42 the cut-off thresholds were 16.8% below the baseline and 5.9% below the old joint arm.

**Predictions**

- below this seed's baseline (0.4337) by 15% or more: under 0.3686
- below this seed's old joint arm (0.3809) by more than 2.9% (the line for three-seed means)
- the count ends within 1% of K

## c. Health flags

- reached the count: no (active_count 1757 against K 1792, -2.0%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.58% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.362 against train_kl_window_mean 0.371 over the last 10% of steps (-2.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.367 | 0.434 [-15.3%] | - | 0.381 [-3.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.358 | 0.424 [-15.5%] | - | 0.371 [-3.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.360 | 0.424 [-15.1%] | - | 0.373 [-3.6%] |
| active_count, final step (neurons per token; nearer K is better) | 1757 | 1792 | - | 1785 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1200: selection numbers at 90% of their final movement
- step 1500: spike: one training batch at 1.71 nats against a mean of 0.510 before it
- step 1650: spike: one training batch at 1.35 nats against a mean of 0.518 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 1850: spike: one training batch at 1.25 nats against a mean of 0.507 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 4700: best validation_kl on the probe batch: 0.359 nats
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0200) from here on
- step 5000: kept set never stops changing (final rate 0.217 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 1970 | - | 0 | 0.670 | 0 | 0 |
| 10 | 2.28 | 2.16 | 2360 | 0.355 | 0.000858 | 0.656 | 0.165 | 0.00351 |
| 20 | 1.39 | 1.46 | 2460 | 0.771 | 0.00228 | 0.649 | 0.412 | 0.00807 |
| 40 | 0.794 | 0.940 | 2480 | 1.55 | 0.00620 | 0.651 | 0.847 | 0.0141 |
| 60 | 0.721 | 0.765 | 2390 | 2.36 | 0.0160 | 0.662 | 1.24 | 0.0173 |
| 120 | 0.691 | 0.697 | 1880 | 3.23 | 0.106 | 0.673 | 2.55 | 0.0231 |
| 220 | 0.618 | 0.630 | 1740 | 2.96 | 0.156 | 0.652 | 4.19 | 0.0296 |
| 420 | 0.677 | 0.652 | 1810 | 2.52 | 0.201 | 0.670 | 6.86 | 0.0397 |
| 800 | 0.536 | 0.535 | 1720 | 0.944 | 0.239 | 0.632 | 9.67 | 0.0456 |
| 1450 | 0.499 | 0.510 | 1740 | 0.233 | 0.275 | 0.611 | 13.0 | 0.0538 |
| 2700 | 0.435 | 0.443 | 1770 | 0.270 | 0.308 | 0.584 | 16.3 | 0.0617 |
| 5000 | 0.360 | 0.361 | 1760 | 0.0200 | 0.293 | 0.544 | 17.2 | 0.0643 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 52.5 | 0.480 | 0.313 | 0.207 | 0.0841 | 0.149 | 2.20 | 1.84 |
| 1 | 40.5 | 0.426 | 0.299 | 0.275 | 0.0762 | 0.293 | 2.89 | 2.36 |
| 2 | 38.4 | 0.453 | 0.318 | 0.229 | 0.0844 | 0.337 | 3.20 | 2.65 |
| 3 | 34.6 | 0.524 | 0.261 | 0.214 | 0.0722 | 0.360 | 3.20 | 2.72 |
| 4 | 36.2 | 0.588 | 0.259 | 0.154 | 0.0713 | 0.400 | 3.20 | 2.76 |
| 5 | 41.2 | 0.585 | 0.260 | 0.155 | 0.0662 | 0.377 | 3.19 | 2.70 |
| 6 | 44.4 | 0.636 | 0.254 | 0.110 | 0.0599 | 0.378 | 3.37 | 2.79 |
| 7 | 38.8 | 0.624 | 0.241 | 0.135 | 0.0444 | 0.387 | 3.32 | 2.82 |
| 8 | 38.4 | 0.620 | 0.243 | 0.138 | 0.0402 | 0.367 | 3.36 | 2.82 |
| 9 | 34.8 | 0.596 | 0.225 | 0.178 | 0.0401 | 0.286 | 3.18 | 2.85 |
| 10 | 36.4 | 0.541 | 0.209 | 0.249 | 0.0402 | 0.242 | 3.06 | 2.94 |
| 11 | 32.3 | 0.583 | 0.230 | 0.187 | 0.0358 | 0.247 | 3.14 | 2.97 |
| 12 | 29.9 | 0.573 | 0.230 | 0.196 | 0.0330 | 0.257 | 3.13 | 3.00 |
| 13 | 30.2 | 0.588 | 0.226 | 0.185 | 0.0282 | 0.297 | 3.21 | 3.10 |
| 14 | 36.0 | 0.608 | 0.211 | 0.181 | 0.0297 | 0.277 | 3.23 | 3.14 |
| 15 | 39.7 | 0.581 | 0.190 | 0.228 | 0.0340 | 0.248 | 3.22 | 3.26 |
| 16 | 81.1 | 0.699 | 0.131 | 0.170 | 0.0396 | 0.180 | 3.26 | 3.40 |
| 17 | 59.8 | 0.693 | 0.113 | 0.194 | 0.0312 | 0.216 | 3.50 | 3.48 |
| 18 | 74.7 | 0.699 | 0.108 | 0.194 | 0.0312 | 0.196 | 3.54 | 3.65 |
| 19 | 101 | 0.705 | 0.0827 | 0.212 | 0.0324 | 0.230 | 3.45 | 3.80 |
| 20 | 97.4 | 0.679 | 0.0688 | 0.252 | 0.0260 | 0.198 | 3.45 | 3.83 |
| 21 | 99.9 | 0.666 | 0.0498 | 0.284 | 0.0226 | 0.198 | 3.40 | 3.84 |
| 22 | 89.2 | 0.628 | 0.0438 | 0.329 | 0.0163 | 0.288 | 3.44 | 3.76 |
| 23 | 90.4 | 0.650 | 0.0401 | 0.310 | 0.0146 | 0.409 | 3.51 | 3.71 |
| 24 | 98.8 | 0.595 | 0.0309 | 0.374 | 0.0128 | 0.460 | 3.50 | 3.72 |
| 25 | 117 | 0.615 | 0.0321 | 0.353 | 0.0128 | 0.442 | 3.55 | 3.80 |
| 26 | 137 | 0.621 | 0.0281 | 0.351 | 0.0185 | 0.254 | 3.39 | 3.90 |
| 27 | 106 | 0.432 | 0.0124 | 0.555 | 0.0317 | 0.222 | 2.50 | 3.81 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
