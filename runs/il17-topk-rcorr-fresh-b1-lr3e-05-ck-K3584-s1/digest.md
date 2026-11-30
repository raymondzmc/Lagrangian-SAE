# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-ck-K3584-s1

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-ck-K3584-s1
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.95% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.386 against train_kl_window_mean 0.408 over the last 10% of steps (-5.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.403 | 0.403 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.386 | 0.386 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.386 | 0.386 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 50: spike: one training batch at 2.72 nats against a mean of 1.15 before it
- step 90: spike: one training batch at 1.64 nats against a mean of 0.775 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 0.931 nats against a mean of 0.455 before it
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3800: correction_update_to_weight_ratio under 1e-4 from here on
- step 4600: best validation_kl on the probe batch: 0.379 nats
- step 5000: kept set never stops changing (final rate 0.239 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.34 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.82 | 2.52 | 3580 | 1.00 | 0.0877 | 0.000543 |
| 20 | 1.66 | 1.80 | 3580 | 1.00 | 0.253 | 0.00143 |
| 40 | 0.997 | 1.15 | 3580 | 1.00 | 0.553 | 0.00276 |
| 60 | 0.811 | 0.896 | 3580 | 1.00 | 0.799 | 0.00386 |
| 120 | 0.650 | 0.681 | 3580 | 1.00 | 1.50 | 0.00549 |
| 220 | 0.579 | 0.615 | 3580 | 1.00 | 2.31 | 0.00666 |
| 420 | 0.523 | 0.537 | 3580 | 1.00 | 3.60 | 0.00790 |
| 800 | 0.498 | 0.505 | 3580 | 1.00 | 5.35 | 0.00936 |
| 1450 | 0.462 | 0.482 | 3580 | 1.00 | 7.55 | 0.0110 |
| 2700 | 0.410 | 0.438 | 3580 | 1.00 | 9.76 | 0.0125 |
| 5000 | 0.386 | 0.410 | 3580 | 1.00 | 10.5 | 0.0131 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.614 | 0.137 | 0.248 | 0.0530 | 0.948 | 0.901 |
| 1 | 128 | 0.479 | 0.134 | 0.387 | 0.0399 | 1.49 | 1.33 |
| 2 | 128 | 0.613 | 0.146 | 0.241 | 0.0526 | 1.77 | 1.49 |
| 3 | 128 | 0.537 | 0.113 | 0.350 | 0.0511 | 1.76 | 1.55 |
| 4 | 128 | 0.660 | 0.126 | 0.214 | 0.0523 | 1.86 | 1.53 |
| 5 | 128 | 0.719 | 0.120 | 0.161 | 0.0477 | 1.80 | 1.54 |
| 6 | 128 | 0.748 | 0.116 | 0.136 | 0.0466 | 1.89 | 1.58 |
| 7 | 128 | 0.735 | 0.115 | 0.150 | 0.0407 | 1.82 | 1.60 |
| 8 | 128 | 0.752 | 0.108 | 0.140 | 0.0330 | 1.89 | 1.61 |
| 9 | 128 | 0.714 | 0.0922 | 0.194 | 0.0312 | 1.84 | 1.65 |
| 10 | 128 | 0.626 | 0.0718 | 0.302 | 0.0298 | 1.85 | 1.69 |
| 11 | 128 | 0.743 | 0.0779 | 0.179 | 0.0239 | 1.84 | 1.71 |
| 12 | 128 | 0.764 | 0.0805 | 0.155 | 0.0231 | 1.88 | 1.73 |
| 13 | 128 | 0.765 | 0.0791 | 0.156 | 0.0178 | 1.92 | 1.77 |
| 14 | 128 | 0.785 | 0.0721 | 0.143 | 0.0164 | 1.95 | 1.80 |
| 15 | 128 | 0.745 | 0.0659 | 0.189 | 0.0180 | 1.98 | 1.90 |
| 16 | 128 | 0.810 | 0.0404 | 0.149 | 0.0269 | 2.09 | 1.98 |
| 17 | 128 | 0.752 | 0.0297 | 0.218 | 0.0146 | 2.20 | 1.96 |
| 18 | 128 | 0.757 | 0.0261 | 0.217 | 0.0150 | 2.20 | 2.05 |
| 19 | 128 | 0.763 | 0.0174 | 0.220 | 0.0188 | 2.21 | 2.08 |
| 20 | 128 | 0.703 | 0.0128 | 0.284 | 0.0135 | 2.29 | 2.17 |
| 21 | 128 | 0.702 | 0.00976 | 0.288 | 0.0107 | 2.33 | 2.21 |
| 22 | 128 | 0.662 | 0.00787 | 0.330 | 0.00980 | 2.32 | 2.25 |
| 23 | 128 | 0.673 | 0.00724 | 0.320 | 0.00881 | 2.40 | 2.23 |
| 24 | 128 | 0.589 | 0.00537 | 0.405 | 0.0114 | 2.33 | 2.26 |
| 25 | 128 | 0.599 | 0.00454 | 0.396 | 0.0181 | 2.29 | 2.30 |
| 26 | 128 | 0.480 | 0.00354 | 0.517 | 0.0251 | 2.11 | 2.31 |
| 27 | 128 | 0.404 | 0.00107 | 0.595 | 0.0263 | 1.51 | 2.20 |

## h. Anomalies

- none flagged
