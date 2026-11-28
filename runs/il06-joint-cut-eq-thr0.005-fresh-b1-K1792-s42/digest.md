# Digest: il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the count is held at K from both sides (a signed multiplier on the relative distance from K)
- config diff from the parent:
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...

## b. Hypothesis and predictions

**Hypothesis**

The same single change as at 128 a layer, at the main setting, where the kept form already passes. At 64 a layer, seed 42: baseline 0.4304, kept form 0.3581 (16.8% lower, count 0.9% under K at the end).

**Predictions**

- not worse than the kept form by more than 1%
- the count ends within 0.5% of K

## c. Health flags

- reached the count: yes (active_count 1777 against K 1792, -0.8%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.63% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.355 against train_kl_window_mean 0.364 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.373 | 0.430 [-13.3%] | - | 0.358 [+4.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.353 | 0.422 [-16.4%] | - | 0.341 [+3.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.356 | 0.422 [-15.8%] | - | 0.345 [+3.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1777 | 1792 | - | 1776 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 230: selection numbers at 90% of their final movement
- step 1050: spike: one training batch at 1.35 nats against a mean of 0.523 before it
- step 1600: spike: one training batch at 1.83 nats against a mean of 0.473 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 1.18 nats against a mean of 0.491 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.348 nats
- step 4950: multiplier within 1% of its final value (1.58) from here on
- step 5000: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.221 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.27 | 2.06 | 2440 | 0.362 | 0.000864 | 0.643 | 0.172 | 0.00363 |
| 20 | 1.62 | 1.40 | 2510 | 0.808 | 0.00230 | 0.638 | 0.421 | 0.00828 |
| 40 | 0.824 | 0.864 | 2550 | 1.62 | 0.00636 | 0.637 | 0.857 | 0.0142 |
| 60 | 0.697 | 0.715 | 2420 | 2.36 | 0.0171 | 0.655 | 1.23 | 0.0171 |
| 120 | 0.656 | 0.680 | 1910 | 3.43 | 0.117 | 0.668 | 2.65 | 0.0240 |
| 220 | 0.691 | 0.684 | 1410 | 2.10 | 0.267 | 0.596 | 4.41 | 0.0321 |
| 420 | 0.609 | 0.623 | 1740 | -1.79 | 0.238 | 0.647 | 7.02 | 0.0397 |
| 800 | 0.558 | 0.594 | 1490 | -0.351 | 0.322 | 0.597 | 9.75 | 0.0471 |
| 1450 | 0.470 | 0.503 | 1990 | -0.611 | 0.261 | 0.604 | 13.2 | 0.0539 |
| 2700 | 0.429 | 0.450 | 1750 | 1.34 | 0.330 | 0.587 | 16.8 | 0.0638 |
| 5000 | 0.356 | 0.369 | 1780 | 1.58 | 0.302 | 0.552 | 17.6 | 0.0658 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 52.4 | 0.460 | 0.340 | 0.200 | 0.0927 | 0.165 | 2.50 | 2.08 |
| 1 | 40.2 | 0.411 | 0.324 | 0.265 | 0.0804 | 0.309 | 3.00 | 2.48 |
| 2 | 37.6 | 0.433 | 0.327 | 0.240 | 0.0793 | 0.343 | 3.19 | 2.66 |
| 3 | 35.6 | 0.522 | 0.267 | 0.211 | 0.0738 | 0.362 | 3.34 | 2.74 |
| 4 | 38.5 | 0.591 | 0.260 | 0.149 | 0.0713 | 0.410 | 3.32 | 2.78 |
| 5 | 43.7 | 0.584 | 0.265 | 0.152 | 0.0671 | 0.381 | 3.28 | 2.72 |
| 6 | 46.2 | 0.638 | 0.256 | 0.106 | 0.0616 | 0.387 | 3.46 | 2.79 |
| 7 | 40.6 | 0.622 | 0.246 | 0.132 | 0.0455 | 0.386 | 3.42 | 2.82 |
| 8 | 41.2 | 0.624 | 0.241 | 0.135 | 0.0402 | 0.363 | 3.46 | 2.83 |
| 9 | 37.1 | 0.602 | 0.225 | 0.173 | 0.0405 | 0.286 | 3.32 | 2.88 |
| 10 | 38.0 | 0.540 | 0.213 | 0.247 | 0.0404 | 0.252 | 3.17 | 2.99 |
| 11 | 33.3 | 0.580 | 0.233 | 0.187 | 0.0362 | 0.258 | 3.26 | 3.04 |
| 12 | 31.2 | 0.574 | 0.231 | 0.196 | 0.0330 | 0.266 | 3.27 | 3.08 |
| 13 | 31.5 | 0.589 | 0.227 | 0.184 | 0.0282 | 0.311 | 3.31 | 3.18 |
| 14 | 37.4 | 0.609 | 0.211 | 0.180 | 0.0305 | 0.297 | 3.34 | 3.25 |
| 15 | 40.5 | 0.577 | 0.193 | 0.230 | 0.0362 | 0.262 | 3.34 | 3.36 |
| 16 | 77.4 | 0.691 | 0.136 | 0.174 | 0.0416 | 0.184 | 3.36 | 3.52 |
| 17 | 59.3 | 0.692 | 0.115 | 0.192 | 0.0317 | 0.233 | 3.64 | 3.59 |
| 18 | 71.2 | 0.696 | 0.110 | 0.194 | 0.0313 | 0.206 | 3.63 | 3.75 |
| 19 | 94.1 | 0.706 | 0.0839 | 0.210 | 0.0333 | 0.228 | 3.49 | 3.87 |
| 20 | 94.1 | 0.678 | 0.0701 | 0.252 | 0.0273 | 0.198 | 3.47 | 3.88 |
| 21 | 96.3 | 0.666 | 0.0503 | 0.284 | 0.0229 | 0.199 | 3.39 | 3.88 |
| 22 | 90.4 | 0.630 | 0.0441 | 0.325 | 0.0163 | 0.312 | 3.43 | 3.78 |
| 23 | 95.4 | 0.654 | 0.0401 | 0.306 | 0.0145 | 0.429 | 3.54 | 3.72 |
| 24 | 105 | 0.601 | 0.0310 | 0.368 | 0.0123 | 0.473 | 3.52 | 3.73 |
| 25 | 123 | 0.615 | 0.0319 | 0.353 | 0.0123 | 0.461 | 3.56 | 3.82 |
| 26 | 139 | 0.621 | 0.0283 | 0.350 | 0.0193 | 0.273 | 3.40 | 3.92 |
| 27 | 106 | 0.427 | 0.0127 | 0.561 | 0.0334 | 0.221 | 2.51 | 3.83 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
