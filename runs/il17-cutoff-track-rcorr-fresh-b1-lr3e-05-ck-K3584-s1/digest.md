# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s1

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s1
- parent: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: no (active_count 3515 against K 3584, -1.9%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.361 against train_kl_window_mean 0.376 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.372 | 0.372 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.349 | 0.349 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.363 | 0.363 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3515 | 3515 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2050: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.18 nats against a mean of 0.392 before it
- step 3400: spike: one training batch at 2.25 nats against a mean of 0.428 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 3900: spike: one training batch at 1.43 nats against a mean of 0.371 before it
- step 4950: best validation_kl on the probe batch: 0.354 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.76 | - | 3350 | 0.736 | 0 | 0 |
| 10 | 1.89 | 2.53 | 3780 | 0.731 | 0.0879 | 0.000565 |
| 20 | 1.55 | 1.65 | 4070 | 0.711 | 0.251 | 0.00140 |
| 40 | 0.898 | 1.08 | 3610 | 0.733 | 0.556 | 0.00282 |
| 60 | 0.764 | 0.808 | 3590 | 0.738 | 0.802 | 0.00388 |
| 120 | 0.600 | 0.632 | 3530 | 0.743 | 1.47 | 0.00546 |
| 220 | 0.551 | 0.562 | 3490 | 0.743 | 2.29 | 0.00668 |
| 420 | 0.482 | 0.482 | 3510 | 0.742 | 3.50 | 0.00786 |
| 800 | 0.449 | 0.460 | 3500 | 0.741 | 5.30 | 0.00935 |
| 1450 | 0.421 | 0.436 | 3520 | 0.741 | 7.45 | 0.0110 |
| 2700 | 0.378 | 0.403 | 3550 | 0.738 | 9.63 | 0.0125 |
| 5000 | 0.363 | 0.375 | 3520 | 0.736 | 10.4 | 0.0133 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 117 | 0.612 | 0.142 | 0.246 | 0.0479 | 1.02 | 0.989 |
| 1 | 130 | 0.485 | 0.128 | 0.387 | 0.0347 | 1.52 | 1.33 |
| 2 | 131 | 0.617 | 0.143 | 0.240 | 0.0418 | 1.78 | 1.47 |
| 3 | 137 | 0.543 | 0.109 | 0.348 | 0.0490 | 1.73 | 1.51 |
| 4 | 139 | 0.661 | 0.123 | 0.216 | 0.0436 | 1.83 | 1.50 |
| 5 | 132 | 0.723 | 0.116 | 0.161 | 0.0504 | 1.75 | 1.51 |
| 6 | 128 | 0.749 | 0.114 | 0.137 | 0.0488 | 1.88 | 1.56 |
| 7 | 125 | 0.731 | 0.116 | 0.153 | 0.0420 | 1.84 | 1.61 |
| 8 | 124 | 0.752 | 0.107 | 0.141 | 0.0349 | 1.92 | 1.62 |
| 9 | 122 | 0.712 | 0.0925 | 0.196 | 0.0349 | 1.85 | 1.66 |
| 10 | 122 | 0.625 | 0.0716 | 0.303 | 0.0353 | 1.86 | 1.71 |
| 11 | 119 | 0.740 | 0.0796 | 0.180 | 0.0292 | 1.84 | 1.72 |
| 12 | 118 | 0.760 | 0.0830 | 0.157 | 0.0294 | 1.89 | 1.75 |
| 13 | 121 | 0.763 | 0.0811 | 0.156 | 0.0225 | 1.91 | 1.78 |
| 14 | 124 | 0.785 | 0.0740 | 0.141 | 0.0204 | 1.90 | 1.84 |
| 15 | 123 | 0.744 | 0.0679 | 0.188 | 0.0211 | 1.95 | 1.94 |
| 16 | 127 | 0.812 | 0.0406 | 0.147 | 0.0344 | 2.10 | 2.01 |
| 17 | 120 | 0.751 | 0.0302 | 0.219 | 0.0181 | 2.22 | 2.00 |
| 18 | 122 | 0.757 | 0.0264 | 0.217 | 0.0178 | 2.20 | 2.07 |
| 19 | 124 | 0.764 | 0.0180 | 0.218 | 0.0203 | 2.18 | 2.09 |
| 20 | 122 | 0.706 | 0.0134 | 0.281 | 0.0143 | 2.24 | 2.19 |
| 21 | 125 | 0.703 | 0.0102 | 0.287 | 0.0109 | 2.27 | 2.20 |
| 22 | 126 | 0.663 | 0.00836 | 0.328 | 0.00800 | 2.26 | 2.23 |
| 23 | 125 | 0.673 | 0.00766 | 0.320 | 0.00556 | 2.33 | 2.22 |
| 24 | 124 | 0.589 | 0.00565 | 0.406 | 0.00788 | 2.25 | 2.22 |
| 25 | 127 | 0.600 | 0.00478 | 0.396 | 0.00992 | 2.22 | 2.25 |
| 26 | 129 | 0.481 | 0.00352 | 0.515 | 0.0160 | 2.06 | 2.26 |
| 27 | 135 | 0.419 | 0.00110 | 0.580 | 0.0182 | 1.46 | 2.17 |

## h. Anomalies

- none flagged
