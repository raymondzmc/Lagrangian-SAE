# Digest: il06-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42

## a. Header

- run: il06-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: no trained correction: the frozen form's thresholds and multiplier alone, dropped neurons at their mean
- config diff from the parent:
  - trainable.correction: recon_skip -> None
  - trainable.correction_lr: 0.0001 -> None
  - trainable.train: both -> mask

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, E: the frozen form without the correction, against top-k alone and the earlier mask alone.

**Predictions**

- below top-k alone by a wide margin (the mask alone beat top-k alone by 44% to 75% on 26 Nov)
- within 10% of the earlier mask alone, or better: the cut-off units matter less without a correction to train beside
- far above the frozen form with the correction

## c. Health flags

- reached the count: yes (active_count 1787 against K 1792, -0.3%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.943 against train_kl_window_mean 0.953 over the last 10% of steps (-1.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.957 | 0.430 [+122.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.938 | 0.422 [+122.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.945 | 0.422 [+123.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1787 | 1792 | - | - |
| trained numbers (count) | 86016 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2400: selection numbers at 90% of their final movement
- step 3750: best validation_kl on the probe batch: 0.934 nats
- step 4700: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.724) from here on
- step 5000: kept set never stops changing (final rate 0.336 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 |
| 10 | 3.07 | 2.49 | 2010 | 0.141 | 0.00102 | 0.675 | 0 |
| 20 | 3.05 | 2.52 | 2020 | 0.130 | 0.00334 | 0.674 | 0 |
| 40 | 2.93 | 2.60 | 2060 | 0.267 | 0.0112 | 0.674 | 0 |
| 60 | 2.63 | 2.16 | 2130 | 0.425 | 0.0227 | 0.670 | 0 |
| 120 | 2.02 | 1.54 | 2260 | 1.55 | 0.0678 | 0.630 | 0 |
| 220 | 1.72 | 1.40 | 1860 | 2.29 | 0.137 | 0.598 | 0 |
| 420 | 1.15 | 1.14 | 1770 | 2.22 | 0.206 | 0.542 | 0 |
| 800 | 1.05 | 1.08 | 1770 | 1.70 | 0.274 | 0.491 | 0 |
| 1450 | 0.987 | 1.01 | 1770 | 1.16 | 0.341 | 0.456 | 0 |
| 2700 | 0.950 | 0.979 | 1770 | 0.869 | 0.403 | 0.435 | 0 |
| 5000 | 0.945 | 0.971 | 1790 | 0.724 | 0.435 | 0.425 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 74.7 | 0.696 | 0 | 0.304 | 0.157 | 0.201 |
| 1 | 51.9 | 0.549 | 0 | 0.451 | 0.0683 | 0.317 |
| 2 | 45.8 | 0.578 | 0 | 0.422 | 0.0710 | 0.353 |
| 3 | 42.7 | 0.627 | 0 | 0.373 | 0.0769 | 0.377 |
| 4 | 43.9 | 0.717 | 0 | 0.283 | 0.0662 | 0.391 |
| 5 | 46.3 | 0.741 | 0 | 0.259 | 0.0654 | 0.384 |
| 6 | 44.7 | 0.806 | 0 | 0.194 | 0.0611 | 0.418 |
| 7 | 36.5 | 0.771 | 0 | 0.229 | 0.0480 | 0.485 |
| 8 | 35.0 | 0.780 | 0 | 0.220 | 0.0389 | 0.527 |
| 9 | 37.0 | 0.738 | 0 | 0.262 | 0.0383 | 0.482 |
| 10 | 50.5 | 0.659 | 0 | 0.341 | 0.0390 | 0.459 |
| 11 | 41.5 | 0.744 | 0 | 0.256 | 0.0348 | 0.439 |
| 12 | 40.7 | 0.730 | 0 | 0.270 | 0.0328 | 0.463 |
| 13 | 39.7 | 0.744 | 0 | 0.256 | 0.0281 | 0.554 |
| 14 | 55.2 | 0.770 | 0 | 0.230 | 0.0272 | 0.545 |
| 15 | 67.6 | 0.714 | 0 | 0.286 | 0.0308 | 0.516 |
| 16 | 127 | 0.803 | 0 | 0.197 | 0.0376 | 0.412 |
| 17 | 85.7 | 0.749 | 0 | 0.251 | 0.0280 | 0.437 |
| 18 | 95.1 | 0.760 | 0 | 0.240 | 0.0301 | 0.431 |
| 19 | 122 | 0.736 | 0 | 0.264 | 0.0336 | 0.425 |
| 20 | 110 | 0.668 | 0 | 0.332 | 0.0274 | 0.386 |
| 21 | 89.8 | 0.612 | 0 | 0.388 | 0.0228 | 0.348 |
| 22 | 67.7 | 0.549 | 0 | 0.451 | 0.0158 | 0.389 |
| 23 | 62.2 | 0.559 | 0 | 0.441 | 0.0122 | 0.519 |
| 24 | 63.1 | 0.476 | 0 | 0.524 | 0.0107 | 0.613 |
| 25 | 68.2 | 0.497 | 0 | 0.503 | 0.0108 | 0.602 |
| 26 | 79.3 | 0.506 | 0 | 0.494 | 0.0161 | 0.372 |
| 27 | 62.5 | 0.294 | 0 | 0.706 | 0.0151 | 0.341 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.506
