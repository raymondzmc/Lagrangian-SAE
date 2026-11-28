# Digest: il06-joint-cut-thr0.005-corr3e-05-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-thr0.005-corr3e-05-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the correction's rate is 3e-05 in place of 1e-4
- config diff from the parent:
  - trainable.correction_lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

The kept form has used the correction's rate tuned for the baseline and the old joint arm (1e-4, the best of three for both at 128). This is its own grid, the same three values. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- 1e-4 stays the best of the three, as for the other two arms

## c. Health flags

- reached the count: yes (active_count 3581 against K 3584, -0.1%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.21% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.278 against train_kl_window_mean 0.286 over the last 10% of steps (-2.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.286 | 0.334 [-14.4%] | - | 0.290 [-1.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.277 | 0.318 [-13.0%] | - | 0.274 [+1.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.277 | 0.318 [-13.0%] | - | 0.277 [-0.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3581 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1900: selection numbers at 90% of their final movement
- step 1900: spike: one training batch at 0.747 nats against a mean of 0.344 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3450: correction_update_to_weight_ratio under 1e-4 from here on
- step 3850: active_count within 1% of K from here on
- step 4850: best validation_kl on the probe batch: 0.276 nats
- step 5000: multiplier within 1% of its final value (0.134) from here on
- step 5000: kept set never stops changing (final rate 0.214 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.66 | 1.34 | 3950 | 0.188 | 0.000924 | 0.747 | 0.0552 | 0.00122 |
| 20 | 1.39 | 1.06 | 4290 | 0.389 | 0.00256 | 0.721 | 0.162 | 0.00329 |
| 40 | 0.734 | 0.759 | 4160 | 0.695 | 0.00639 | 0.737 | 0.350 | 0.00678 |
| 60 | 0.581 | 0.612 | 4150 | 1.06 | 0.0114 | 0.740 | 0.520 | 0.00920 |
| 120 | 0.505 | 0.530 | 3760 | 1.69 | 0.0581 | 0.742 | 1.05 | 0.0138 |
| 220 | 0.470 | 0.484 | 3450 | 1.50 | 0.0975 | 0.720 | 1.67 | 0.0181 |
| 420 | 0.408 | 0.428 | 3480 | 1.13 | 0.112 | 0.708 | 2.48 | 0.0216 |
| 800 | 0.380 | 0.395 | 3520 | 0.533 | 0.138 | 0.688 | 3.57 | 0.0258 |
| 1450 | 0.344 | 0.357 | 3530 | 0.232 | 0.167 | 0.661 | 4.78 | 0.0301 |
| 2700 | 0.307 | 0.319 | 3550 | 0.194 | 0.195 | 0.633 | 6.00 | 0.0344 |
| 5000 | 0.277 | 0.288 | 3580 | 0.134 | 0.200 | 0.615 | 6.46 | 0.0360 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 122 | 0.595 | 0.164 | 0.241 | 0.0585 | 0.117 | 0.782 | 0.708 |
| 1 | 97.1 | 0.481 | 0.177 | 0.342 | 0.0488 | 0.174 | 1.04 | 0.963 |
| 2 | 91.6 | 0.508 | 0.183 | 0.309 | 0.0510 | 0.171 | 1.11 | 1.05 |
| 3 | 85.3 | 0.570 | 0.153 | 0.277 | 0.0482 | 0.185 | 1.15 | 1.08 |
| 4 | 85.7 | 0.638 | 0.161 | 0.200 | 0.0474 | 0.196 | 1.19 | 1.11 |
| 5 | 92.5 | 0.653 | 0.164 | 0.184 | 0.0451 | 0.184 | 1.16 | 1.10 |
| 6 | 92.5 | 0.709 | 0.161 | 0.130 | 0.0439 | 0.188 | 1.23 | 1.15 |
| 7 | 79.2 | 0.689 | 0.152 | 0.159 | 0.0323 | 0.205 | 1.20 | 1.17 |
| 8 | 77.9 | 0.685 | 0.156 | 0.159 | 0.0282 | 0.217 | 1.25 | 1.19 |
| 9 | 82.2 | 0.662 | 0.141 | 0.197 | 0.0254 | 0.182 | 1.20 | 1.20 |
| 10 | 94.7 | 0.602 | 0.129 | 0.269 | 0.0252 | 0.161 | 1.18 | 1.23 |
| 11 | 90.2 | 0.674 | 0.133 | 0.194 | 0.0228 | 0.162 | 1.20 | 1.24 |
| 12 | 91.8 | 0.664 | 0.132 | 0.204 | 0.0214 | 0.162 | 1.20 | 1.24 |
| 13 | 86.6 | 0.674 | 0.132 | 0.195 | 0.0177 | 0.185 | 1.22 | 1.27 |
| 14 | 102 | 0.687 | 0.124 | 0.189 | 0.0178 | 0.178 | 1.24 | 1.29 |
| 15 | 111 | 0.645 | 0.120 | 0.235 | 0.0198 | 0.171 | 1.28 | 1.33 |
| 16 | 195 | 0.752 | 0.0787 | 0.169 | 0.0207 | 0.211 | 1.30 | 1.39 |
| 17 | 139 | 0.718 | 0.0725 | 0.209 | 0.0153 | 0.173 | 1.40 | 1.41 |
| 18 | 163 | 0.728 | 0.0659 | 0.206 | 0.0153 | 0.183 | 1.39 | 1.46 |
| 19 | 211 | 0.730 | 0.0468 | 0.223 | 0.0155 | 0.266 | 1.35 | 1.47 |
| 20 | 190 | 0.688 | 0.0379 | 0.274 | 0.0130 | 0.205 | 1.33 | 1.48 |
| 21 | 180 | 0.660 | 0.0269 | 0.313 | 0.0106 | 0.185 | 1.31 | 1.47 |
| 22 | 155 | 0.619 | 0.0231 | 0.358 | 0.00825 | 0.220 | 1.29 | 1.44 |
| 23 | 148 | 0.643 | 0.0212 | 0.336 | 0.00653 | 0.329 | 1.30 | 1.41 |
| 24 | 158 | 0.586 | 0.0162 | 0.398 | 0.00602 | 0.339 | 1.27 | 1.40 |
| 25 | 180 | 0.613 | 0.0155 | 0.372 | 0.00594 | 0.275 | 1.28 | 1.41 |
| 26 | 220 | 0.627 | 0.0120 | 0.361 | 0.00788 | 0.170 | 1.25 | 1.42 |
| 27 | 159 | 0.391 | 0.00420 | 0.604 | 0.00639 | 0.212 | 0.896 | 1.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
