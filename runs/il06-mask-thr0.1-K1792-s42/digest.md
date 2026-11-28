# Digest: il06-mask-thr0.1-K1792-s42

## a. Header

- run: il06-mask-thr0.1-K1792-s42
- parent: il06-mask-K4312-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: 64 neurons a layer on average (K = 1,792) in place of 154; thresholds at 0.1, no correction
- config diff from the parent:
  - eval.matched.target_l0: 4312.0 -> 1792.0
  - objective.terms: [{'count': 'active', 'target': 4312.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 4312.0 -> 1792.0
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

For B4: the thresholds keep the rate chosen for the mask alone, and no mask-alone run exists at this count. The two-rate procedure of 21 Nov: the lower validation KL at exactly K is kept.

**Predictions**

- at 1% and at 5% the rate 0.1 was chosen; expected here too
- compare with il06-mask-thr0.01-K1792-s42

## c. Health flags

- reached the count: no (active_count 1763 against K 1792, -1.6%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.965 against train_kl_window_mean 0.993 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.989 | 0.435 [+127.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.961 | 0.429 [+124.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.957 | 0.429 [+123.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1763 | 1792 | - | - |
| trained numbers (count) | 86016 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2200: selection numbers at 90% of their final movement
- step 4400: best validation_kl on the probe batch: 0.956 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.694) from here on
- step 5000: kept set never stops changing (final rate 0.342 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 5.52 | - | 2060 | - | 0 | 0.207 | 0 |
| 10 | 5.44 | 4.77 | 2170 | 0.00120 | 0.00560 | 0.203 | 0 |
| 20 | 5.08 | 4.60 | 2350 | 0.139 | 0.0175 | 0.201 | 0 |
| 40 | 3.94 | 3.39 | 3010 | 1.04 | 0.0561 | 0.203 | 0 |
| 60 | 2.88 | 2.63 | 2990 | 2.38 | 0.125 | 0.245 | 0 |
| 120 | 2.20 | 1.64 | 1950 | 3.03 | 0.377 | 0.325 | 0 |
| 220 | 1.87 | 1.35 | 1850 | 2.87 | 0.508 | 0.339 | 0 |
| 420 | 1.26 | 1.20 | 1770 | 2.62 | 0.646 | 0.347 | 0 |
| 800 | 1.11 | 1.13 | 1730 | 1.88 | 0.809 | 0.348 | 0 |
| 1450 | 1.05 | 1.06 | 1780 | 1.15 | 0.982 | 0.345 | 0 |
| 2700 | 1.00 | 1.02 | 1780 | 0.779 | 1.15 | 0.348 | 0 |
| 5000 | 0.957 | 1.02 | 1760 | 0.694 | 1.22 | 0.357 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 78.2 | 0.689 | 0 | 0.311 | 0.0982 | 0.389 |
| 1 | 48.6 | 0.533 | 0 | 0.467 | 0.0751 | 0.655 |
| 2 | 38.1 | 0.591 | 0 | 0.409 | 0.0769 | 0.704 |
| 3 | 34.5 | 0.619 | 0 | 0.381 | 0.0772 | 0.803 |
| 4 | 36.7 | 0.712 | 0 | 0.288 | 0.0700 | 0.783 |
| 5 | 42.7 | 0.736 | 0 | 0.264 | 0.0680 | 0.755 |
| 6 | 40.6 | 0.800 | 0 | 0.200 | 0.0627 | 0.794 |
| 7 | 31.7 | 0.759 | 0 | 0.241 | 0.0511 | 0.898 |
| 8 | 32.6 | 0.772 | 0 | 0.228 | 0.0409 | 0.883 |
| 9 | 38.2 | 0.728 | 0 | 0.272 | 0.0393 | 0.866 |
| 10 | 54.3 | 0.653 | 0 | 0.347 | 0.0384 | 0.924 |
| 11 | 44.8 | 0.737 | 0 | 0.263 | 0.0341 | 0.904 |
| 12 | 43.6 | 0.722 | 0 | 0.278 | 0.0332 | 0.941 |
| 13 | 41.6 | 0.735 | 0 | 0.265 | 0.0277 | 0.997 |
| 14 | 57.6 | 0.763 | 0 | 0.237 | 0.0277 | 1.08 |
| 15 | 67.8 | 0.709 | 0 | 0.291 | 0.0310 | 1.16 |
| 16 | 134 | 0.806 | 0 | 0.194 | 0.0375 | 1.13 |
| 17 | 86.3 | 0.749 | 0 | 0.251 | 0.0287 | 1.25 |
| 18 | 102 | 0.758 | 0 | 0.242 | 0.0297 | 1.43 |
| 19 | 130 | 0.731 | 0 | 0.269 | 0.0340 | 1.43 |
| 20 | 114 | 0.664 | 0 | 0.336 | 0.0294 | 1.60 |
| 21 | 92.5 | 0.613 | 0 | 0.387 | 0.0255 | 2.06 |
| 22 | 63.8 | 0.544 | 0 | 0.456 | 0.0184 | 2.62 |
| 23 | 53.8 | 0.549 | 0 | 0.451 | 0.0145 | 3.14 |
| 24 | 55.2 | 0.463 | 0 | 0.537 | 0.0141 | 3.23 |
| 25 | 57.6 | 0.484 | 0 | 0.516 | 0.0150 | 2.93 |
| 26 | 76.6 | 0.506 | 0 | 0.494 | 0.0204 | 2.57 |
| 27 | 65.9 | 0.296 | 0 | 0.704 | 0.0181 | 3.35 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.504
