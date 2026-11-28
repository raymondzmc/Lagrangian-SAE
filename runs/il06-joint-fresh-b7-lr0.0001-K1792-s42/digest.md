# Digest: il06-joint-fresh-b7-lr0.0001-K1792-s42

## a. Header

- run: il06-joint-fresh-b7-lr0.0001-K1792-s42
- parent: il06-joint-fresh-b4-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 37125 steps; mask kind threshold; correction recon_skip
- change from the parent: 297,000 contexts in place of 160,000: every context of the pool once
- config diff from the parent:
  - optim.train_contexts: 160000 -> 297000
  - trainable.mask.average_from_step: 19000 -> 35269

## b. Hypothesis and predictions

**Hypothesis**

B4's last leg for the joint arm. Its lead over the baseline was 11.5%, 14.7% and 11.0% at 1, 2 and 4 times the tokens (each arm at its best rate).

**Predictions**

- lower than at 4 times (0.3125)
- lead over il06-topk-rcorr-fresh-b7-lr0.0001-K1792-s42 between 9% and 16% again: the ordering of 5,000 steps holds to the longest run
- if the lead falls under 4.3% (the line for one seed), the selection's value does not survive the baseline's convergence

## c. Health flags

- reached the count: yes (active_count 1780 against K 1792, -0.7%)
- NaN or spike: yes (0 non-finite values, 15 of 782 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.02% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.284 against train_kl_window_mean 0.291 over the last 10% of steps (-2.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.289 | 0.321 [-10.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.277 | 0.314 [-11.7%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.279 | 0.314 [-11.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1780 | 1792 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 37125 | 37125 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 700: spike: one training batch at 1.70 nats against a mean of 0.589 before it
- step 1750: spike: one training batch at 2.15 nats against a mean of 0.524 before it
- step 6850: spike: one training batch at 1.20 nats against a mean of 0.488 before it
- step 7550: selection numbers at 90% of their final movement
- step 14700: output_share_from_bypass at 90% of its final value
- step 15300: re-mixing matrix at 90% of its final change
- step 16250: bypass matrix at 90% of its final norm
- step 36900: correction_update_to_weight_ratio under 1e-4 from here on
- step 37050: best validation_kl on the probe batch: 0.275 nats
- step 37050: active_count within 1% of K from here on
- step 37125: multiplier within 1% of its final value (0.0986) from here on
- step 37125: kept set never stops changing (final rate 0.297 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 3.77 | 3.80 | 5030 | 1.91 | 0.00526 | 0.174 | 0.167 | 0.00412 |
| 20 | 2.12 | 2.41 | 4140 | 3.24 | 0.0207 | 0.201 | 0.397 | 0.00904 |
| 50 | 1.04 | 1.10 | 2600 | 5.10 | 0.158 | 0.280 | 1.02 | 0.0183 |
| 120 | 0.918 | 0.933 | 1750 | 4.93 | 0.420 | 0.333 | 2.79 | 0.0291 |
| 270 | 0.690 | 0.698 | 1670 | 3.93 | 0.494 | 0.355 | 4.57 | 0.0337 |
| 600 | 0.577 | 0.608 | 1740 | 2.21 | 0.638 | 0.387 | 7.43 | 0.0406 |
| 1400 | 0.509 | 0.525 | 1750 | 0.298 | 0.850 | 0.402 | 11.9 | 0.0510 |
| 3150 | 0.528 | 0.565 | 1790 | 0.290 | 1.23 | 0.406 | 20.3 | 0.0735 |
| 7150 | 0.499 | 0.497 | 1750 | 0.135 | 1.72 | 0.388 | 32.4 | 0.101 |
| 16300 | 0.390 | 0.412 | 1790 | 0.0922 | 2.07 | 0.377 | 46.3 | 0.128 |
| 37125 | 0.279 | 0.295 | 1780 | 0.0986 | 1.94 | 0.374 | 50.3 | 0.139 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 38.4 | 0.300 | 0.551 | 0.149 | 0.230 | 0.781 | 10.8 | 6.39 |
| 1 | 18.3 | 0.367 | 0.461 | 0.173 | 0.170 | 2.16 | 9.72 | 6.11 |
| 2 | 21.3 | 0.403 | 0.450 | 0.147 | 0.158 | 2.00 | 10.3 | 6.49 |
| 3 | 21.4 | 0.427 | 0.432 | 0.142 | 0.155 | 2.08 | 10.1 | 7.15 |
| 4 | 23.4 | 0.494 | 0.389 | 0.117 | 0.129 | 2.10 | 9.66 | 7.48 |
| 5 | 29.7 | 0.454 | 0.406 | 0.140 | 0.122 | 1.73 | 10.2 | 7.35 |
| 6 | 33.1 | 0.497 | 0.413 | 0.0902 | 0.119 | 1.71 | 10.3 | 7.68 |
| 7 | 28.6 | 0.495 | 0.390 | 0.116 | 0.0877 | 1.73 | 10.5 | 7.72 |
| 8 | 31.1 | 0.481 | 0.402 | 0.118 | 0.0749 | 1.63 | 10.5 | 7.72 |
| 9 | 31.5 | 0.471 | 0.380 | 0.149 | 0.0743 | 1.59 | 10.1 | 8.05 |
| 10 | 34.8 | 0.439 | 0.357 | 0.204 | 0.0655 | 1.54 | 9.85 | 8.34 |
| 11 | 33.7 | 0.452 | 0.389 | 0.159 | 0.0573 | 1.58 | 10.2 | 8.66 |
| 12 | 31.4 | 0.440 | 0.395 | 0.165 | 0.0451 | 1.56 | 10.3 | 8.94 |
| 13 | 31.8 | 0.439 | 0.404 | 0.157 | 0.0467 | 1.57 | 10.3 | 9.19 |
| 14 | 37.1 | 0.456 | 0.381 | 0.163 | 0.0506 | 1.56 | 10.2 | 9.47 |
| 15 | 41.5 | 0.419 | 0.356 | 0.226 | 0.0832 | 1.55 | 10.1 | 9.93 |
| 16 | 62.5 | 0.504 | 0.306 | 0.191 | 0.0792 | 1.44 | 9.38 | 10.7 |
| 17 | 67.0 | 0.607 | 0.222 | 0.171 | 0.0465 | 1.62 | 9.42 | 10.9 |
| 18 | 92.0 | 0.613 | 0.213 | 0.174 | 0.0422 | 1.83 | 9.32 | 11.3 |
| 19 | 121 | 0.641 | 0.171 | 0.188 | 0.0412 | 1.78 | 8.73 | 11.8 |
| 20 | 119 | 0.626 | 0.147 | 0.227 | 0.0337 | 2.05 | 8.46 | 11.6 |
| 21 | 126 | 0.631 | 0.109 | 0.260 | 0.0297 | 2.66 | 8.26 | 11.4 |
| 22 | 101 | 0.594 | 0.102 | 0.304 | 0.0251 | 3.33 | 8.15 | 10.8 |
| 23 | 90.8 | 0.608 | 0.0984 | 0.294 | 0.0220 | 4.14 | 8.41 | 10.5 |
| 24 | 97.1 | 0.551 | 0.0869 | 0.362 | 0.0230 | 4.14 | 8.41 | 10.6 |
| 25 | 123 | 0.581 | 0.0930 | 0.326 | 0.0217 | 3.66 | 8.39 | 11.3 |
| 26 | 172 | 0.578 | 0.0814 | 0.341 | 0.0316 | 3.16 | 7.89 | 12.3 |
| 27 | 121 | 0.345 | 0.0351 | 0.620 | 0.185 | 4.71 | 6.98 | 12.7 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.496
- layers whose output is more than half bypass: [0]
