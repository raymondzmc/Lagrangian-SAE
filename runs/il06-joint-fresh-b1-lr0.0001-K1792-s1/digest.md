# Digest: il06-joint-fresh-b1-lr0.0001-K1792-s1

## a. Header

- run: il06-joint-fresh-b1-lr0.0001-K1792-s1
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Reference: the second and third seed of the joint arm at 64 a layer.

**Predictions**

- within 2% of seed 42 (0.3807)
- lower than il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s1, by 9% to 15%

## c. Health flags

- reached the count: yes (active_count 1796 against K 1792, +0.2%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.57% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.378 against train_kl_window_mean 0.381 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.379 | 0.436 [-13.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.373 | 0.428 [-12.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.377 | 0.428 [-11.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1796 | 1792 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1100: spike: one training batch at 1.56 nats against a mean of 0.547 before it
- step 1300: spike: one training batch at 1.45 nats against a mean of 0.547 before it
- step 1850: selection numbers at 90% of their final movement
- step 1950: spike: one training batch at 1.36 nats against a mean of 0.503 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 4750: best validation_kl on the probe batch: 0.375 nats
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.139) from here on
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.50 | - | 2110 | - | 0 | 0.203 | 0 | 0 |
| 10 | 3.85 | 4.05 | 4460 | 2.05 | 0.00522 | 0.182 | 0.158 | 0.00415 |
| 20 | 2.57 | 2.55 | 3830 | 2.86 | 0.0199 | 0.207 | 0.377 | 0.00877 |
| 40 | 1.84 | 1.23 | 2920 | 4.31 | 0.0908 | 0.254 | 0.805 | 0.0162 |
| 60 | 1.63 | 1.03 | 2240 | 4.86 | 0.206 | 0.298 | 1.15 | 0.0200 |
| 120 | 2.36 | 0.859 | 1960 | 4.18 | 0.368 | 0.296 | 2.30 | 0.0251 |
| 220 | 1.27 | 0.781 | 1780 | 3.68 | 0.431 | 0.351 | 3.91 | 0.0314 |
| 420 | 0.687 | 0.707 | 1630 | 2.62 | 0.547 | 0.365 | 5.82 | 0.0367 |
| 800 | 0.594 | 0.569 | 1690 | 1.16 | 0.676 | 0.396 | 8.51 | 0.0440 |
| 1450 | 0.533 | 0.576 | 1740 | 0.369 | 0.817 | 0.410 | 11.5 | 0.0515 |
| 2700 | 0.443 | 0.437 | 1780 | 0.118 | 0.936 | 0.413 | 14.5 | 0.0583 |
| 5000 | 0.377 | 0.385 | 1800 | 0.139 | 0.961 | 0.416 | 15.6 | 0.0611 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 50.3 | 0.509 | 0.262 | 0.229 | 0.0944 | 0.374 | 1.48 | 1.23 |
| 1 | 34.1 | 0.419 | 0.267 | 0.314 | 0.0761 | 0.683 | 2.06 | 1.72 |
| 2 | 29.0 | 0.443 | 0.279 | 0.278 | 0.0809 | 0.672 | 2.54 | 2.13 |
| 3 | 26.6 | 0.508 | 0.248 | 0.244 | 0.0692 | 0.761 | 2.65 | 2.24 |
| 4 | 28.9 | 0.584 | 0.242 | 0.174 | 0.0675 | 0.778 | 2.87 | 2.21 |
| 5 | 33.5 | 0.581 | 0.247 | 0.172 | 0.0632 | 0.725 | 2.74 | 2.16 |
| 6 | 37.7 | 0.640 | 0.238 | 0.121 | 0.0589 | 0.697 | 2.96 | 2.21 |
| 7 | 31.9 | 0.616 | 0.235 | 0.150 | 0.0418 | 0.712 | 2.88 | 2.27 |
| 8 | 33.3 | 0.617 | 0.232 | 0.152 | 0.0383 | 0.667 | 2.89 | 2.27 |
| 9 | 33.2 | 0.588 | 0.217 | 0.196 | 0.0373 | 0.636 | 2.74 | 2.34 |
| 10 | 39.5 | 0.537 | 0.194 | 0.268 | 0.0368 | 0.664 | 2.66 | 2.44 |
| 11 | 35.9 | 0.571 | 0.225 | 0.204 | 0.0340 | 0.675 | 2.68 | 2.50 |
| 12 | 33.8 | 0.569 | 0.224 | 0.207 | 0.0311 | 0.669 | 2.61 | 2.52 |
| 13 | 33.2 | 0.584 | 0.216 | 0.200 | 0.0266 | 0.695 | 2.67 | 2.59 |
| 14 | 40.7 | 0.601 | 0.204 | 0.195 | 0.0279 | 0.733 | 2.72 | 2.64 |
| 15 | 43.1 | 0.564 | 0.191 | 0.246 | 0.0328 | 0.746 | 2.71 | 2.85 |
| 16 | 105 | 0.704 | 0.123 | 0.172 | 0.0361 | 0.778 | 3.01 | 2.99 |
| 17 | 67.9 | 0.696 | 0.108 | 0.197 | 0.0295 | 0.888 | 3.33 | 3.04 |
| 18 | 84.2 | 0.698 | 0.105 | 0.197 | 0.0305 | 1.07 | 3.41 | 3.32 |
| 19 | 115 | 0.712 | 0.0791 | 0.209 | 0.0326 | 1.08 | 3.32 | 3.48 |
| 20 | 109 | 0.680 | 0.0682 | 0.252 | 0.0264 | 1.30 | 3.44 | 3.58 |
| 21 | 114 | 0.667 | 0.0480 | 0.285 | 0.0222 | 1.67 | 3.38 | 3.62 |
| 22 | 92.3 | 0.626 | 0.0425 | 0.331 | 0.0171 | 2.12 | 3.41 | 3.59 |
| 23 | 82.9 | 0.643 | 0.0403 | 0.316 | 0.0166 | 2.56 | 3.48 | 3.57 |
| 24 | 89.7 | 0.584 | 0.0329 | 0.383 | 0.0144 | 2.65 | 3.42 | 3.62 |
| 25 | 108 | 0.603 | 0.0329 | 0.364 | 0.0149 | 2.41 | 3.49 | 3.76 |
| 26 | 149 | 0.616 | 0.0273 | 0.357 | 0.0229 | 2.05 | 3.34 | 3.89 |
| 27 | 114 | 0.429 | 0.0109 | 0.560 | 0.0271 | 2.53 | 2.38 | 3.95 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
