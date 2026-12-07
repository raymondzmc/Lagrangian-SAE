# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K2304-s42

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K2304-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: yes (0 non-finite values, 19 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.30% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.637 against train_kl_window_mean 0.727 over the last 10% of steps (-12.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.719 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.644 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.644 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 190: spike: one training batch at 5.11 nats against a mean of 1.39 before it
- step 200: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 3.21 nats against a mean of 0.960 before it
- step 2200: bypass matrix at 90% of its final norm
- step 3650: spike: one training batch at 2.61 nats against a mean of 0.801 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4700: best validation_kl on the probe batch: 0.627 nats
- step 5000: kept set never stops changing (final rate 0.334 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.91 | - | 2300 | 1.00 | 0 | 0 |
| 10 | 5.47 | 5.42 | 2300 | 1.00 | 0.174 | 0.00405 |
| 20 | 3.73 | 4.68 | 2300 | 1.00 | 0.471 | 0.00934 |
| 40 | 1.34 | 1.66 | 2300 | 1.00 | 1.16 | 0.0154 |
| 60 | 1.16 | 1.34 | 2300 | 1.00 | 1.83 | 0.0193 |
| 120 | 0.937 | 1.08 | 2300 | 1.00 | 3.89 | 0.0256 |
| 220 | 3.43 | 1.79 | 2300 | 1.00 | 8.05 | 0.0483 |
| 420 | 1.06 | 1.08 | 2300 | 1.00 | 11.0 | 0.0415 |
| 800 | 0.999 | 1.16 | 2300 | 1.00 | 15.2 | 0.0469 |
| 1450 | 1.06 | 1.02 | 2300 | 1.00 | 19.9 | 0.0537 |
| 2700 | 0.732 | 0.856 | 2300 | 1.00 | 24.4 | 0.0551 |
| 5000 | 0.644 | 0.717 | 2300 | 1.00 | 25.5 | 0.0549 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.367 | 0.336 | 0.297 | 0.0668 | 2.24 | 2.37 |
| 1 | 64.0 | 0.344 | 0.422 | 0.234 | 0.0381 | 2.85 | 2.26 |
| 2 | 64.0 | 0.452 | 0.386 | 0.161 | 0.0300 | 3.12 | 2.91 |
| 3 | 64.0 | 0.526 | 0.316 | 0.158 | 0.0306 | 3.48 | 3.00 |
| 4 | 64.0 | 0.429 | 0.255 | 0.316 | 0.0289 | 3.92 | 3.28 |
| 5 | 64.0 | 0.497 | 0.220 | 0.283 | 0.0285 | 3.84 | 3.47 |
| 6 | 64.0 | 0.549 | 0.204 | 0.247 | 0.0544 | 4.08 | 3.52 |
| 7 | 64.0 | 0.617 | 0.231 | 0.152 | 0.0311 | 4.25 | 3.62 |
| 8 | 64.0 | 0.663 | 0.209 | 0.128 | 0.0394 | 4.18 | 3.63 |
| 9 | 64.0 | 0.649 | 0.207 | 0.143 | 0.0339 | 4.08 | 3.62 |
| 10 | 64.0 | 0.635 | 0.206 | 0.160 | 0.0356 | 4.26 | 3.59 |
| 11 | 64.0 | 0.619 | 0.212 | 0.169 | 0.0375 | 4.29 | 3.58 |
| 12 | 64.0 | 0.627 | 0.197 | 0.176 | 0.0364 | 4.24 | 3.59 |
| 13 | 64.0 | 0.637 | 0.213 | 0.150 | 0.0301 | 4.26 | 3.58 |
| 14 | 64.0 | 0.634 | 0.218 | 0.148 | 0.0336 | 4.28 | 3.58 |
| 15 | 64.0 | 0.654 | 0.223 | 0.123 | 0.0269 | 4.32 | 3.58 |
| 16 | 64.0 | 0.601 | 0.204 | 0.195 | 0.0265 | 4.18 | 3.61 |
| 17 | 64.0 | 0.628 | 0.223 | 0.149 | 0.0226 | 4.24 | 3.66 |
| 18 | 64.0 | 0.670 | 0.218 | 0.112 | 0.0241 | 4.16 | 3.68 |
| 19 | 64.0 | 0.634 | 0.179 | 0.186 | 0.0212 | 4.17 | 3.70 |
| 20 | 64.0 | 0.692 | 0.182 | 0.126 | 0.0205 | 4.42 | 3.73 |
| 21 | 64.0 | 0.743 | 0.171 | 0.0867 | 0.0208 | 4.43 | 3.77 |
| 22 | 64.0 | 0.740 | 0.129 | 0.131 | 0.0277 | 4.57 | 3.89 |
| 23 | 64.0 | 0.721 | 0.0984 | 0.181 | 0.0271 | 4.63 | 3.96 |
| 24 | 64.0 | 0.687 | 0.0781 | 0.235 | 0.0214 | 4.64 | 4.05 |
| 25 | 64.0 | 0.739 | 0.0740 | 0.187 | 0.0195 | 4.74 | 4.13 |
| 26 | 64.0 | 0.717 | 0.0665 | 0.216 | 0.0179 | 4.78 | 4.21 |
| 27 | 64.0 | 0.728 | 0.0616 | 0.210 | 0.0195 | 4.83 | 4.28 |
| 28 | 64.0 | 0.712 | 0.0502 | 0.238 | 0.0210 | 4.82 | 4.36 |
| 29 | 64.0 | 0.672 | 0.0422 | 0.286 | 0.0191 | 4.84 | 4.40 |
| 30 | 64.0 | 0.625 | 0.0362 | 0.339 | 0.0216 | 4.85 | 4.47 |
| 31 | 64.0 | 0.626 | 0.0328 | 0.341 | 0.0309 | 4.79 | 4.52 |
| 32 | 64.0 | 0.661 | 0.0337 | 0.305 | 0.0282 | 4.90 | 4.64 |
| 33 | 64.0 | 0.591 | 0.0270 | 0.382 | 0.0284 | 4.64 | 4.68 |
| 34 | 64.0 | 0.333 | 0.0156 | 0.652 | 0.0594 | 4.37 | 4.64 |
| 35 | 64.0 | 0.601 | 0.00627 | 0.393 | 0.0876 | 3.05 | 4.45 |

## h. Anomalies

- the probe took 2530 of 24600 seconds, over the 10% allowed
