# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K9216-s42

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K9216-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 9216 against K 9216, +0.0%)
- NaN or spike: yes (0 non-finite values, 34 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.42% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.427 against train_kl_window_mean 0.492 over the last 10% of steps (-13.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.481 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.416 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.416 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9216 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 650: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 3.14 nats against a mean of 0.709 before it
- step 1950: bypass matrix at 90% of its final norm
- step 2000: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 2.70 nats against a mean of 0.659 before it
- step 4200: spike: one training batch at 2.28 nats against a mean of 0.514 before it
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.416 nats
- step 5000: kept set never stops changing (final rate 0.280 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.05 | - | 9220 | 1.00 | 0 | 0 |
| 10 | 1.81 | 3.04 | 9220 | 1.00 | 0.212 | 0.00355 |
| 20 | 0.978 | 1.38 | 9220 | 1.00 | 0.526 | 0.00752 |
| 40 | 0.661 | 0.842 | 9220 | 1.00 | 1.03 | 0.0105 |
| 60 | 0.625 | 0.700 | 9220 | 1.00 | 1.53 | 0.0129 |
| 120 | 0.787 | 0.923 | 9220 | 1.00 | 4.07 | 0.0221 |
| 220 | 0.560 | 0.691 | 9220 | 1.00 | 6.83 | 0.0251 |
| 420 | 0.668 | 0.804 | 9220 | 1.00 | 10.8 | 0.0326 |
| 800 | 0.721 | 0.769 | 9220 | 1.00 | 15.7 | 0.0382 |
| 1450 | 0.728 | 0.754 | 9220 | 1.00 | 20.5 | 0.0454 |
| 2700 | 0.530 | 0.611 | 9220 | 1.00 | 24.8 | 0.0464 |
| 5000 | 0.416 | 0.482 | 9220 | 1.00 | 25.8 | 0.0449 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.371 | 0.352 | 0.277 | 0.0921 | 3.16 | 3.12 |
| 1 | 256 | 0.367 | 0.408 | 0.225 | 0.0595 | 3.29 | 2.61 |
| 2 | 256 | 0.449 | 0.391 | 0.161 | 0.0255 | 3.45 | 2.89 |
| 3 | 256 | 0.535 | 0.300 | 0.165 | 0.0277 | 3.90 | 3.30 |
| 4 | 256 | 0.447 | 0.220 | 0.332 | 0.0267 | 4.11 | 3.48 |
| 5 | 256 | 0.512 | 0.188 | 0.299 | 0.0218 | 4.36 | 3.67 |
| 6 | 256 | 0.629 | 0.153 | 0.217 | 0.0319 | 4.22 | 3.74 |
| 7 | 256 | 0.633 | 0.206 | 0.161 | 0.0225 | 4.22 | 3.79 |
| 8 | 256 | 0.679 | 0.187 | 0.134 | 0.0282 | 4.17 | 3.80 |
| 9 | 256 | 0.664 | 0.188 | 0.147 | 0.0268 | 4.13 | 3.75 |
| 10 | 256 | 0.646 | 0.193 | 0.161 | 0.0289 | 4.20 | 3.71 |
| 11 | 256 | 0.642 | 0.193 | 0.165 | 0.0268 | 4.11 | 3.68 |
| 12 | 256 | 0.648 | 0.181 | 0.172 | 0.0246 | 4.15 | 3.69 |
| 13 | 256 | 0.668 | 0.192 | 0.140 | 0.0224 | 4.19 | 3.67 |
| 14 | 256 | 0.665 | 0.197 | 0.138 | 0.0268 | 4.18 | 3.68 |
| 15 | 256 | 0.692 | 0.198 | 0.110 | 0.0212 | 4.23 | 3.69 |
| 16 | 256 | 0.635 | 0.180 | 0.185 | 0.0176 | 4.23 | 3.74 |
| 17 | 256 | 0.670 | 0.193 | 0.136 | 0.0176 | 4.30 | 3.79 |
| 18 | 256 | 0.709 | 0.190 | 0.102 | 0.0182 | 4.23 | 3.84 |
| 19 | 256 | 0.678 | 0.153 | 0.169 | 0.0144 | 4.30 | 3.90 |
| 20 | 256 | 0.727 | 0.157 | 0.116 | 0.0138 | 4.54 | 3.93 |
| 21 | 256 | 0.776 | 0.147 | 0.0771 | 0.0131 | 4.48 | 3.98 |
| 22 | 256 | 0.763 | 0.116 | 0.121 | 0.0163 | 4.55 | 4.09 |
| 23 | 256 | 0.740 | 0.0890 | 0.171 | 0.0181 | 4.59 | 4.16 |
| 24 | 256 | 0.711 | 0.0687 | 0.220 | 0.0129 | 4.56 | 4.19 |
| 25 | 256 | 0.764 | 0.0637 | 0.172 | 0.0125 | 4.65 | 4.23 |
| 26 | 256 | 0.746 | 0.0557 | 0.199 | 0.0118 | 4.65 | 4.26 |
| 27 | 256 | 0.761 | 0.0496 | 0.189 | 0.00990 | 4.68 | 4.28 |
| 28 | 256 | 0.749 | 0.0385 | 0.212 | 0.0132 | 4.68 | 4.33 |
| 29 | 256 | 0.712 | 0.0318 | 0.256 | 0.0108 | 4.68 | 4.34 |
| 30 | 256 | 0.674 | 0.0265 | 0.299 | 0.0101 | 4.73 | 4.38 |
| 31 | 256 | 0.683 | 0.0228 | 0.294 | 0.0110 | 4.72 | 4.41 |
| 32 | 256 | 0.719 | 0.0224 | 0.259 | 0.0156 | 4.78 | 4.47 |
| 33 | 256 | 0.659 | 0.0182 | 0.323 | 0.0139 | 4.65 | 4.48 |
| 34 | 256 | 0.408 | 0.0118 | 0.580 | 0.0358 | 4.43 | 4.41 |
| 35 | 256 | 0.634 | 0.00518 | 0.360 | 0.0289 | 3.27 | 4.20 |

## h. Anomalies

- the probe took 2510 of 24600 seconds, over the 10% allowed
