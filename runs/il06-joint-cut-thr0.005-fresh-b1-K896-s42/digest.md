# Digest: il06-joint-cut-thr0.005-fresh-b1-K896-s42

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K896-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 32 neurons a layer on average (K = 896) in place of 64
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 896.0, 'sense': 'upper', '...
  - trainable.mask.initial_active: 1792.0 -> 896.0

## b. Hypothesis and predictions

**Hypothesis**

Done asks that the method be not worse on average at 32 a layer. The old joint arm is 14.7% below the baseline there.

**Predictions**

- below the baseline (0.5481)
- at 32 a layer the gain over the old arm (0.4677) is smaller than at 64; at 256 larger
- the count ends within 1% of K

## c. Health flags

- reached the count: no (active_count 878.5 against K 896.0, -2.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.12% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.458 against train_kl_window_mean 0.462 over the last 10% of steps (-0.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.462 | 0.548 [-15.7%] | - | 0.468 [-1.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.451 | 0.529 [-14.8%] | - | 0.464 [-2.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.452 | 0.529 [-14.6%] | - | 0.467 [-3.3%] |
| active_count, final step (neurons per token; nearer K is better) | 878.5 | 896.0 | - | 891.5 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1200: selection numbers at 90% of their final movement
- step 1600: spike: one training batch at 1.43 nats against a mean of 0.614 before it
- step 2150: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2900: spike: one training batch at 1.17 nats against a mean of 0.559 before it
- step 2950: spike: one training batch at 1.36 nats against a mean of 0.556 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.451 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.224 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.42 | - | 1050 | - | 0 | 0.618 | 0 | 0 |
| 10 | 3.00 | 3.24 | 1300 | 0.473 | 0.000784 | 0.596 | 0.157 | 0.00376 |
| 20 | 2.13 | 2.23 | 1440 | 1.20 | 0.00225 | 0.566 | 0.411 | 0.00872 |
| 40 | 1.14 | 1.22 | 1420 | 2.40 | 0.00771 | 0.576 | 0.878 | 0.0166 |
| 60 | 0.954 | 0.966 | 1320 | 3.47 | 0.0231 | 0.600 | 1.24 | 0.0194 |
| 120 | 0.897 | 0.904 | 949 | 4.72 | 0.136 | 0.623 | 2.53 | 0.0271 |
| 220 | 0.829 | 0.837 | 857 | 4.25 | 0.186 | 0.598 | 4.19 | 0.0349 |
| 420 | 0.797 | 0.765 | 874 | 3.48 | 0.210 | 0.597 | 6.38 | 0.0426 |
| 800 | 0.648 | 0.692 | 869 | 2.19 | 0.258 | 0.579 | 9.36 | 0.0510 |
| 1450 | 0.615 | 0.642 | 869 | 0.597 | 0.331 | 0.559 | 13.2 | 0.0620 |
| 2700 | 0.547 | 0.563 | 875 | 0.390 | 0.354 | 0.533 | 16.5 | 0.0701 |
| 5000 | 0.452 | 0.464 | 878 | 0 | 0.335 | 0.487 | 17.7 | 0.0746 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 24.1 | 0.436 | 0.361 | 0.203 | 0.117 | 0.184 | 2.46 | 2.06 |
| 1 | 20.6 | 0.409 | 0.315 | 0.276 | 0.101 | 0.346 | 2.86 | 2.30 |
| 2 | 19.4 | 0.418 | 0.330 | 0.251 | 0.0893 | 0.408 | 3.01 | 2.53 |
| 3 | 19.2 | 0.510 | 0.273 | 0.217 | 0.0852 | 0.420 | 3.26 | 2.65 |
| 4 | 22.2 | 0.581 | 0.267 | 0.152 | 0.0765 | 0.482 | 3.29 | 2.64 |
| 5 | 22.5 | 0.565 | 0.275 | 0.160 | 0.0730 | 0.442 | 3.28 | 2.57 |
| 6 | 23.9 | 0.622 | 0.266 | 0.112 | 0.0712 | 0.452 | 3.47 | 2.60 |
| 7 | 20.7 | 0.604 | 0.257 | 0.139 | 0.0521 | 0.448 | 3.41 | 2.65 |
| 8 | 19.4 | 0.598 | 0.257 | 0.144 | 0.0484 | 0.416 | 3.42 | 2.64 |
| 9 | 16.0 | 0.570 | 0.245 | 0.185 | 0.0473 | 0.319 | 3.22 | 2.70 |
| 10 | 15.6 | 0.497 | 0.231 | 0.272 | 0.0504 | 0.289 | 3.08 | 2.82 |
| 11 | 12.6 | 0.515 | 0.273 | 0.213 | 0.0411 | 0.290 | 2.97 | 2.88 |
| 12 | 11.3 | 0.506 | 0.277 | 0.217 | 0.0367 | 0.297 | 2.94 | 2.93 |
| 13 | 11.6 | 0.520 | 0.269 | 0.212 | 0.0322 | 0.335 | 3.00 | 3.03 |
| 14 | 13.1 | 0.537 | 0.255 | 0.208 | 0.0343 | 0.303 | 3.01 | 3.08 |
| 15 | 14.8 | 0.506 | 0.228 | 0.265 | 0.0413 | 0.278 | 3.01 | 3.25 |
| 16 | 25.9 | 0.612 | 0.174 | 0.214 | 0.0553 | 0.202 | 3.28 | 3.47 |
| 17 | 26.0 | 0.655 | 0.128 | 0.217 | 0.0381 | 0.245 | 3.68 | 3.57 |
| 18 | 31.9 | 0.654 | 0.124 | 0.222 | 0.0392 | 0.219 | 3.65 | 3.83 |
| 19 | 46.3 | 0.664 | 0.0969 | 0.239 | 0.0458 | 0.240 | 3.61 | 4.05 |
| 20 | 47.9 | 0.637 | 0.0816 | 0.282 | 0.0361 | 0.216 | 3.70 | 4.17 |
| 21 | 48.2 | 0.629 | 0.0611 | 0.310 | 0.0322 | 0.218 | 3.66 | 4.26 |
| 22 | 46.1 | 0.595 | 0.0539 | 0.351 | 0.0244 | 0.297 | 3.75 | 4.23 |
| 23 | 50.4 | 0.621 | 0.0494 | 0.330 | 0.0199 | 0.450 | 3.87 | 4.18 |
| 24 | 56.5 | 0.564 | 0.0382 | 0.398 | 0.0180 | 0.526 | 3.88 | 4.20 |
| 25 | 68.1 | 0.574 | 0.0391 | 0.387 | 0.0188 | 0.526 | 3.95 | 4.34 |
| 26 | 76.5 | 0.577 | 0.0352 | 0.388 | 0.0271 | 0.288 | 3.79 | 4.50 |
| 27 | 67.6 | 0.401 | 0.0144 | 0.585 | 0.0356 | 0.260 | 2.69 | 4.44 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
