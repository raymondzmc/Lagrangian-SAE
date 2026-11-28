# Digest: il06-joint-fresh-b1-lr0.0001-K1792-s0

## a. Header

- run: il06-joint-fresh-b1-lr0.0001-K1792-s0
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Reference: the second and third seed of the joint arm at 64 a layer.

**Predictions**

- within 2% of seed 42 (0.3807)
- lower than il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0, by 9% to 15%

## c. Health flags

- reached the count: yes (active_count 1785 against K 1792, -0.4%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.39% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.376 against train_kl_window_mean 0.383 over the last 10% of steps (-1.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.381 | 0.434 [-12.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.371 | 0.424 [-12.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.373 | 0.424 [-11.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1785 | 1792 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 430: spike: one training batch at 1.56 nats against a mean of 0.646 before it
- step 1100: spike: one training batch at 1.28 nats against a mean of 0.539 before it
- step 1500: spike: one training batch at 1.30 nats against a mean of 0.522 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 1900: selection numbers at 90% of their final movement
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 4400: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.372 nats
- step 5000: multiplier within 1% of its final value (0.0665) from here on
- step 5000: kept set never stops changing (final rate 0.224 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.55 | - | 2190 | - | 0 | 0.204 | 0 | 0 |
| 10 | 3.75 | 4.01 | 4450 | 1.73 | 0.00524 | 0.187 | 0.163 | 0.00417 |
| 20 | 2.28 | 2.47 | 3980 | 2.98 | 0.0203 | 0.205 | 0.388 | 0.00887 |
| 40 | 1.17 | 1.33 | 2990 | 4.51 | 0.0943 | 0.257 | 0.814 | 0.0161 |
| 60 | 1.00 | 1.05 | 2210 | 5.01 | 0.215 | 0.300 | 1.20 | 0.0206 |
| 120 | 0.867 | 0.886 | 1590 | 4.36 | 0.386 | 0.326 | 2.31 | 0.0265 |
| 220 | 0.696 | 0.700 | 1680 | 3.81 | 0.429 | 0.348 | 3.63 | 0.0301 |
| 420 | 0.665 | 0.646 | 1650 | 2.69 | 0.541 | 0.373 | 5.80 | 0.0368 |
| 800 | 0.551 | 0.556 | 1700 | 1.01 | 0.661 | 0.397 | 8.34 | 0.0425 |
| 1450 | 0.515 | 0.522 | 1750 | 0.303 | 0.806 | 0.406 | 11.6 | 0.0499 |
| 2700 | 0.439 | 0.465 | 1760 | 0.199 | 0.957 | 0.418 | 15.0 | 0.0588 |
| 5000 | 0.373 | 0.372 | 1780 | 0.0665 | 0.981 | 0.417 | 16.0 | 0.0615 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 48.9 | 0.485 | 0.296 | 0.219 | 0.0830 | 0.394 | 1.78 | 1.54 |
| 1 | 33.5 | 0.413 | 0.289 | 0.298 | 0.0712 | 0.734 | 2.49 | 2.09 |
| 2 | 28.6 | 0.438 | 0.309 | 0.253 | 0.0794 | 0.715 | 2.73 | 2.32 |
| 3 | 25.6 | 0.511 | 0.253 | 0.236 | 0.0745 | 0.777 | 2.92 | 2.42 |
| 4 | 28.2 | 0.588 | 0.245 | 0.167 | 0.0683 | 0.802 | 2.95 | 2.43 |
| 5 | 34.1 | 0.580 | 0.249 | 0.170 | 0.0630 | 0.711 | 2.86 | 2.36 |
| 6 | 36.3 | 0.637 | 0.242 | 0.120 | 0.0587 | 0.724 | 3.06 | 2.42 |
| 7 | 32.2 | 0.619 | 0.232 | 0.148 | 0.0430 | 0.715 | 2.96 | 2.45 |
| 8 | 31.8 | 0.613 | 0.235 | 0.152 | 0.0398 | 0.678 | 2.98 | 2.41 |
| 9 | 31.5 | 0.586 | 0.220 | 0.194 | 0.0384 | 0.669 | 2.87 | 2.48 |
| 10 | 38.0 | 0.536 | 0.198 | 0.267 | 0.0379 | 0.678 | 2.80 | 2.57 |
| 11 | 35.7 | 0.570 | 0.226 | 0.203 | 0.0345 | 0.684 | 2.88 | 2.61 |
| 12 | 32.2 | 0.567 | 0.226 | 0.207 | 0.0313 | 0.684 | 2.76 | 2.60 |
| 13 | 32.3 | 0.582 | 0.221 | 0.197 | 0.0271 | 0.698 | 2.78 | 2.67 |
| 14 | 40.9 | 0.603 | 0.205 | 0.192 | 0.0289 | 0.732 | 2.85 | 2.72 |
| 15 | 42.1 | 0.571 | 0.188 | 0.241 | 0.0343 | 0.774 | 2.88 | 2.89 |
| 16 | 102 | 0.707 | 0.122 | 0.171 | 0.0370 | 0.795 | 3.04 | 2.99 |
| 17 | 68.1 | 0.694 | 0.107 | 0.199 | 0.0292 | 0.918 | 3.33 | 3.08 |
| 18 | 84.3 | 0.698 | 0.104 | 0.198 | 0.0298 | 1.06 | 3.45 | 3.37 |
| 19 | 112 | 0.710 | 0.0799 | 0.210 | 0.0336 | 1.12 | 3.36 | 3.57 |
| 20 | 108 | 0.682 | 0.0683 | 0.250 | 0.0263 | 1.30 | 3.44 | 3.64 |
| 21 | 117 | 0.672 | 0.0476 | 0.281 | 0.0229 | 1.68 | 3.40 | 3.66 |
| 22 | 91.7 | 0.629 | 0.0432 | 0.328 | 0.0175 | 2.13 | 3.41 | 3.62 |
| 23 | 84.3 | 0.641 | 0.0401 | 0.319 | 0.0163 | 2.60 | 3.47 | 3.59 |
| 24 | 90.4 | 0.584 | 0.0330 | 0.383 | 0.0149 | 2.69 | 3.42 | 3.64 |
| 25 | 110 | 0.603 | 0.0330 | 0.364 | 0.0147 | 2.55 | 3.49 | 3.78 |
| 26 | 151 | 0.617 | 0.0275 | 0.356 | 0.0222 | 2.24 | 3.32 | 3.91 |
| 27 | 114 | 0.436 | 0.0109 | 0.553 | 0.0251 | 2.70 | 2.36 | 3.93 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.505
