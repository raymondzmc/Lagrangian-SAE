# Digest: il06-joint-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il06-joint-fresh-b1-lr3e-05-K3584-s42
- parent: il06-joint-fresh-b1-lr3e-05-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64; thresholds at 0.1, the correction at 3e-05
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Reference: the joint arm's grid at 128 a layer. At 64 it leads the baseline by 11% to 15%; at 154 a layer on the old text (5%) the lead was 4%, inside the noise.

**Predictions**

- compare with il06-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- the lead at 128 lies between the 64-a-layer one (11.5% at this budget) and the 154-a-layer one (4%)

## c. Health flags

- reached the count: yes (active_count 3566 against K 3584, -0.5%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.297 against train_kl_window_mean 0.314 over the last 10% of steps (-5.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.315 | - (not scored) [-] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.297 | 0.645 [-54.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.299 | 0.645 [-53.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3566 | 3584 | - | - |
| trained numbers (count) | 58834944 | - | - | - |
| training steps (count) | 5000 | 80 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1700: selection numbers at 90% of their final movement
- step 2100: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 3250: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.293 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0903) from here on
- step 5000: kept set never stops changing (final rate 0.233 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.96 | - | 4100 | - | 0 | 0.269 | 0 | 0 |
| 10 | 3.08 | 2.92 | 5230 | 0.544 | 0.00740 | 0.268 | 0.0582 | 0.00159 |
| 20 | 2.43 | 2.11 | 6470 | 1.60 | 0.0215 | 0.263 | 0.161 | 0.00381 |
| 40 | 1.10 | 1.16 | 4940 | 2.24 | 0.0859 | 0.317 | 0.349 | 0.00749 |
| 60 | 0.877 | 0.886 | 3850 | 2.39 | 0.187 | 0.363 | 0.515 | 0.0104 |
| 120 | 0.638 | 0.671 | 3500 | 2.14 | 0.323 | 0.405 | 0.946 | 0.0140 |
| 220 | 0.538 | 0.554 | 3550 | 1.80 | 0.405 | 0.428 | 1.44 | 0.0168 |
| 420 | 0.469 | 0.477 | 3440 | 1.29 | 0.523 | 0.449 | 2.14 | 0.0199 |
| 800 | 0.411 | 0.439 | 3510 | 0.533 | 0.661 | 0.460 | 3.15 | 0.0237 |
| 1450 | 0.392 | 0.400 | 3570 | 0.216 | 0.800 | 0.457 | 4.34 | 0.0280 |
| 2700 | 0.339 | 0.359 | 3550 | 0.172 | 0.913 | 0.465 | 5.61 | 0.0324 |
| 5000 | 0.299 | 0.316 | 3570 | 0.0903 | 0.923 | 0.491 | 6.13 | 0.0341 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 119 | 0.597 | 0.153 | 0.250 | 0.0659 | 0.433 | 0.639 | 0.588 |
| 1 | 88.1 | 0.470 | 0.170 | 0.360 | 0.0547 | 0.684 | 0.890 | 0.842 |
| 2 | 74.0 | 0.488 | 0.182 | 0.330 | 0.0633 | 0.645 | 0.975 | 0.947 |
| 3 | 65.5 | 0.554 | 0.149 | 0.297 | 0.0551 | 0.701 | 1.03 | 0.965 |
| 4 | 66.6 | 0.633 | 0.152 | 0.215 | 0.0509 | 0.670 | 1.09 | 0.975 |
| 5 | 76.7 | 0.644 | 0.157 | 0.198 | 0.0491 | 0.612 | 1.04 | 0.964 |
| 6 | 78.8 | 0.704 | 0.155 | 0.142 | 0.0489 | 0.606 | 1.10 | 0.996 |
| 7 | 66.5 | 0.673 | 0.156 | 0.171 | 0.0358 | 0.617 | 1.06 | 1.03 |
| 8 | 66.5 | 0.675 | 0.150 | 0.175 | 0.0289 | 0.633 | 1.08 | 1.02 |
| 9 | 74.6 | 0.652 | 0.135 | 0.213 | 0.0270 | 0.622 | 1.06 | 1.05 |
| 10 | 94.2 | 0.592 | 0.121 | 0.287 | 0.0252 | 0.659 | 1.06 | 1.12 |
| 11 | 92.5 | 0.660 | 0.132 | 0.209 | 0.0234 | 0.640 | 1.08 | 1.12 |
| 12 | 95.0 | 0.655 | 0.129 | 0.216 | 0.0211 | 0.621 | 1.08 | 1.12 |
| 13 | 81.2 | 0.659 | 0.130 | 0.210 | 0.0189 | 0.680 | 1.08 | 1.15 |
| 14 | 103 | 0.679 | 0.122 | 0.200 | 0.0189 | 0.704 | 1.13 | 1.18 |
| 15 | 114 | 0.635 | 0.121 | 0.243 | 0.0219 | 0.710 | 1.19 | 1.25 |
| 16 | 234 | 0.757 | 0.0738 | 0.170 | 0.0192 | 0.727 | 1.27 | 1.29 |
| 17 | 148 | 0.717 | 0.0688 | 0.214 | 0.0162 | 0.825 | 1.37 | 1.30 |
| 18 | 178 | 0.728 | 0.0625 | 0.209 | 0.0159 | 0.946 | 1.39 | 1.37 |
| 19 | 235 | 0.731 | 0.0440 | 0.225 | 0.0160 | 0.980 | 1.36 | 1.41 |
| 20 | 211 | 0.688 | 0.0357 | 0.277 | 0.0132 | 1.14 | 1.36 | 1.43 |
| 21 | 195 | 0.660 | 0.0253 | 0.315 | 0.0106 | 1.49 | 1.34 | 1.43 |
| 22 | 152 | 0.618 | 0.0227 | 0.359 | 0.00919 | 1.90 | 1.33 | 1.42 |
| 23 | 133 | 0.639 | 0.0205 | 0.341 | 0.00800 | 2.38 | 1.33 | 1.40 |
| 24 | 144 | 0.582 | 0.0156 | 0.403 | 0.00745 | 2.45 | 1.28 | 1.39 |
| 25 | 176 | 0.608 | 0.0142 | 0.378 | 0.00692 | 2.41 | 1.30 | 1.40 |
| 26 | 239 | 0.624 | 0.0112 | 0.364 | 0.00748 | 2.29 | 1.26 | 1.42 |
| 27 | 165 | 0.388 | 0.00440 | 0.608 | 0.00767 | 3.40 | 0.885 | 1.43 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
