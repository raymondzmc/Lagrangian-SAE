# Digest: il17-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il17-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: no trained correction
- config diff from the parent:
  - trainable.correction: recon_skip -> None
  - trainable.correction_lr: 3e-05 -> None
  - trainable.train: both -> mask

## b. Hypothesis and predictions

**Hypothesis**

Remove-one on Qwen3-1.7B, 128 a layer: the frozen form without the correction. Seed 42.

**Predictions**

- far above the frozen form with the correction (two to three times, as on Qwen3-0.6B)

## c. Health flags

- reached the count: no (active_count 3523 against K 3584, -1.7%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.90% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.714 against train_kl_window_mean 0.799 over the last 10% of steps (-10.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.813 | 0.405 [+100.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.711 | 0.380 [+87.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.704 | 0.380 [+85.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3523 | 3584 | - | - |
| trained numbers (count) | 172032 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 210: spike: one training batch at 3.30 nats against a mean of 1.15 before it
- step 550: spike: one training batch at 3.29 nats against a mean of 1.13 before it
- step 1700: spike: one training batch at 1.88 nats against a mean of 0.862 before it
- step 2400: selection numbers at 90% of their final movement
- step 4950: best validation_kl on the probe batch: 0.703 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.866) from here on
- step 5000: kept set never stops changing (final rate 0.287 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.735 | 0 |
| 10 | 2.79 | 2.83 | 3370 | 0.0103 | 0.000868 | 0.737 | 0 |
| 20 | 2.76 | 2.92 | 3380 | 0.234 | 0.00257 | 0.736 | 0 |
| 40 | 2.58 | 2.69 | 3470 | 0.184 | 0.00815 | 0.737 | 0 |
| 60 | 2.34 | 2.62 | 3570 | 0.259 | 0.0159 | 0.736 | 0 |
| 120 | 1.48 | 1.66 | 4100 | 1.16 | 0.0458 | 0.690 | 0 |
| 220 | 1.10 | 1.40 | 4030 | 3.15 | 0.0873 | 0.654 | 0 |
| 420 | 1.04 | 1.40 | 3480 | 3.90 | 0.177 | 0.609 | 0 |
| 800 | 0.916 | 1.06 | 3430 | 3.09 | 0.254 | 0.562 | 0 |
| 1450 | 0.804 | 0.878 | 3460 | 1.68 | 0.321 | 0.521 | 0 |
| 2700 | 0.734 | 0.857 | 3490 | 0.954 | 0.381 | 0.491 | 0 |
| 5000 | 0.704 | 0.819 | 3520 | 0.866 | 0.412 | 0.476 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 138 | 0.709 | 0 | 0.291 | 0.0850 | 0.171 |
| 1 | 119 | 0.501 | 0 | 0.499 | 0.0385 | 0.238 |
| 2 | 109 | 0.666 | 0 | 0.334 | 0.0462 | 0.279 |
| 3 | 89.8 | 0.543 | 0 | 0.457 | 0.0499 | 0.327 |
| 4 | 91.2 | 0.699 | 0 | 0.301 | 0.0625 | 0.326 |
| 5 | 101 | 0.781 | 0 | 0.219 | 0.0556 | 0.306 |
| 6 | 103 | 0.813 | 0 | 0.187 | 0.0544 | 0.336 |
| 7 | 81.2 | 0.791 | 0 | 0.209 | 0.0472 | 0.391 |
| 8 | 86.3 | 0.812 | 0 | 0.188 | 0.0401 | 0.402 |
| 9 | 90.3 | 0.752 | 0 | 0.248 | 0.0380 | 0.373 |
| 10 | 110 | 0.624 | 0 | 0.376 | 0.0378 | 0.353 |
| 11 | 89.3 | 0.773 | 0 | 0.227 | 0.0341 | 0.370 |
| 12 | 92.0 | 0.798 | 0 | 0.202 | 0.0296 | 0.389 |
| 13 | 93.0 | 0.797 | 0 | 0.203 | 0.0251 | 0.443 |
| 14 | 119 | 0.826 | 0 | 0.174 | 0.0211 | 0.443 |
| 15 | 137 | 0.782 | 0 | 0.218 | 0.0234 | 0.439 |
| 16 | 238 | 0.839 | 0 | 0.161 | 0.0262 | 0.368 |
| 17 | 166 | 0.752 | 0 | 0.248 | 0.0177 | 0.401 |
| 18 | 171 | 0.766 | 0 | 0.234 | 0.0174 | 0.392 |
| 19 | 199 | 0.765 | 0 | 0.235 | 0.0193 | 0.371 |
| 20 | 176 | 0.689 | 0 | 0.311 | 0.0131 | 0.352 |
| 21 | 147 | 0.678 | 0 | 0.322 | 0.00931 | 0.379 |
| 22 | 130 | 0.621 | 0 | 0.379 | 0.00605 | 0.563 |
| 23 | 122 | 0.608 | 0 | 0.392 | 0.00420 | 0.724 |
| 24 | 127 | 0.505 | 0 | 0.495 | 0.00484 | 0.730 |
| 25 | 139 | 0.508 | 0 | 0.492 | 0.00569 | 0.693 |
| 26 | 143 | 0.390 | 0 | 0.610 | 0.00816 | 0.578 |
| 27 | 115 | 0.289 | 0 | 0.711 | 0.0116 | 0.401 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
