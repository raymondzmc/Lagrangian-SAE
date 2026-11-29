# Digest: il17-joint-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il17-joint-fresh-b1-lr3e-05-K3584-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: thresholds in each neuron's own scale at rate 0.1 and kernel width 0.2 (the old joint arm) in place of the layer's cut-off at 0.005 and 0.5
- config diff from the parent:
  - optim.lr: 0.005 -> 0.1
  - trainable.mask.bandwidth: 0.5 -> 0.2
  - trainable.mask.units: layer_cut -> neuron

## b. Hypothesis and predictions

**Hypothesis**

Remove-one on Qwen3-1.7B, 128 a layer: the frozen form without its cut-off units. Seed 42.

**Predictions**

- above the frozen form (0.4727 at 64, 0.3487 at 128) by 3% to 8%, as on Qwen3-0.6B (5.9% at 64)
- the count ends within 2% of K

## c. Health flags

- reached the count: yes (active_count 3588 against K 3584, +0.1%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.53% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.365 against train_kl_window_mean 0.392 over the last 10% of steps (-6.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.388 | 0.405 [-4.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.356 | 0.380 [-6.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.356 | 0.380 [-6.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3588 | 3584 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1550: output_share_from_bypass at 90% of its final value
- step 1800: selection numbers at 90% of their final movement
- step 2400: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4500: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.356 nats
- step 5000: multiplier within 1% of its final value (0.118) from here on
- step 5000: kept set never stops changing (final rate 0.271 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.25 | - | 2640 | - | 0 | 0.170 | 0 | 0 |
| 10 | 4.41 | 5.13 | 6840 | 1.12 | 0.00703 | 0.171 | 0.110 | 0.00101 |
| 20 | 2.94 | 3.42 | 11500 | 4.69 | 0.0273 | 0.158 | 0.284 | 0.00198 |
| 40 | 1.37 | 1.51 | 9580 | 7.58 | 0.128 | 0.199 | 0.606 | 0.00325 |
| 60 | 1.04 | 1.10 | 7460 | 9.05 | 0.282 | 0.244 | 0.873 | 0.00442 |
| 120 | 0.844 | 0.854 | 3650 | 10.1 | 0.763 | 0.313 | 1.64 | 0.00731 |
| 220 | 0.701 | 0.746 | 3300 | 9.35 | 0.900 | 0.324 | 2.50 | 0.00880 |
| 420 | 0.603 | 0.631 | 3090 | 7.35 | 1.01 | 0.336 | 3.73 | 0.0100 |
| 800 | 0.527 | 0.559 | 3160 | 3.41 | 1.14 | 0.351 | 5.38 | 0.0111 |
| 1450 | 0.451 | 0.483 | 3570 | 0.386 | 1.25 | 0.367 | 7.41 | 0.0118 |
| 2700 | 0.408 | 0.426 | 3560 | 0.326 | 1.39 | 0.382 | 9.54 | 0.0131 |
| 5000 | 0.356 | 0.387 | 3590 | 0.118 | 1.44 | 0.395 | 10.2 | 0.0134 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 80.7 | 0.604 | 0.142 | 0.254 | 0.0583 | 0.487 | 0.816 | 0.862 |
| 1 | 87.9 | 0.449 | 0.151 | 0.401 | 0.0390 | 1.07 | 1.44 | 1.35 |
| 2 | 76.7 | 0.575 | 0.158 | 0.267 | 0.0479 | 1.02 | 1.74 | 1.42 |
| 3 | 66.9 | 0.502 | 0.117 | 0.381 | 0.0581 | 1.10 | 1.71 | 1.47 |
| 4 | 63.8 | 0.639 | 0.129 | 0.232 | 0.0587 | 0.972 | 1.74 | 1.45 |
| 5 | 77.4 | 0.695 | 0.126 | 0.179 | 0.0540 | 0.755 | 1.68 | 1.46 |
| 6 | 84.3 | 0.731 | 0.119 | 0.150 | 0.0545 | 0.810 | 1.76 | 1.50 |
| 7 | 61.8 | 0.707 | 0.121 | 0.172 | 0.0453 | 0.831 | 1.74 | 1.53 |
| 8 | 73.2 | 0.732 | 0.112 | 0.156 | 0.0372 | 0.795 | 1.80 | 1.56 |
| 9 | 74.0 | 0.684 | 0.0960 | 0.220 | 0.0377 | 0.753 | 1.76 | 1.61 |
| 10 | 97.0 | 0.595 | 0.0769 | 0.328 | 0.0319 | 0.761 | 1.81 | 1.68 |
| 11 | 88.3 | 0.700 | 0.0898 | 0.211 | 0.0334 | 0.793 | 1.78 | 1.69 |
| 12 | 88.5 | 0.722 | 0.0937 | 0.184 | 0.0283 | 0.869 | 1.80 | 1.72 |
| 13 | 90.7 | 0.727 | 0.0903 | 0.183 | 0.0246 | 0.924 | 1.82 | 1.76 |
| 14 | 99.5 | 0.754 | 0.0823 | 0.164 | 0.0227 | 0.967 | 1.89 | 1.78 |
| 15 | 108 | 0.711 | 0.0793 | 0.210 | 0.0228 | 1.04 | 1.95 | 1.96 |
| 16 | 216 | 0.816 | 0.0403 | 0.144 | 0.0248 | 1.15 | 2.19 | 2.00 |
| 17 | 133 | 0.742 | 0.0320 | 0.226 | 0.0181 | 1.46 | 2.22 | 1.99 |
| 18 | 155 | 0.756 | 0.0276 | 0.217 | 0.0177 | 1.97 | 2.23 | 2.08 |
| 19 | 184 | 0.772 | 0.0184 | 0.210 | 0.0185 | 2.44 | 2.30 | 2.16 |
| 20 | 181 | 0.716 | 0.0132 | 0.271 | 0.0128 | 3.32 | 2.33 | 2.22 |
| 21 | 187 | 0.718 | 0.00968 | 0.272 | 0.0107 | 4.60 | 2.34 | 2.23 |
| 22 | 174 | 0.676 | 0.00790 | 0.316 | 0.00781 | 5.82 | 2.32 | 2.25 |
| 23 | 180 | 0.680 | 0.00721 | 0.313 | 0.00586 | 7.56 | 2.37 | 2.23 |
| 24 | 185 | 0.597 | 0.00522 | 0.398 | 0.00813 | 7.38 | 2.23 | 2.24 |
| 25 | 216 | 0.605 | 0.00435 | 0.390 | 0.00809 | 6.66 | 2.14 | 2.26 |
| 26 | 238 | 0.489 | 0.00305 | 0.508 | 0.0121 | 6.11 | 1.91 | 2.26 |
| 27 | 220 | 0.377 | 0.00113 | 0.622 | 0.0161 | 6.10 | 1.37 | 2.29 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
