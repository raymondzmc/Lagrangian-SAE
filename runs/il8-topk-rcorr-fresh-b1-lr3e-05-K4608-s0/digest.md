# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K4608-s0

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K4608-s0
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4608 against K 4608, +0.0%)
- NaN or spike: yes (0 non-finite values, 29 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.70% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.528 against train_kl_window_mean 0.582 over the last 10% of steps (-9.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.584 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.527 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.527 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 500: output_share_from_bypass at 90% of its final value
- step 800: spike: one training batch at 3.90 nats against a mean of 0.868 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3650: spike: one training batch at 2.41 nats against a mean of 0.635 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4200: spike: one training batch at 2.41 nats against a mean of 0.594 before it
- step 4750: best validation_kl on the probe batch: 0.520 nats
- step 5000: kept set never stops changing (final rate 0.366 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.51 | - | 4610 | 1.00 | 0 | 0 |
| 10 | 3.74 | 4.66 | 4610 | 1.00 | 0.201 | 0.00421 |
| 20 | 1.46 | 2.39 | 4610 | 1.00 | 0.546 | 0.00937 |
| 40 | 0.907 | 1.05 | 4610 | 1.00 | 1.13 | 0.0133 |
| 60 | 0.783 | 0.898 | 4610 | 1.00 | 1.63 | 0.0154 |
| 120 | 0.759 | 0.843 | 4610 | 1.00 | 3.72 | 0.0223 |
| 220 | 0.766 | 0.859 | 4610 | 1.00 | 6.54 | 0.0274 |
| 420 | 0.783 | 0.888 | 4610 | 1.00 | 10.5 | 0.0345 |
| 800 | 0.828 | 0.906 | 4610 | 1.00 | 15.6 | 0.0410 |
| 1450 | 0.665 | 0.763 | 4610 | 1.00 | 20.7 | 0.0441 |
| 2700 | 0.618 | 0.664 | 4610 | 1.00 | 24.6 | 0.0483 |
| 5000 | 0.527 | 0.600 | 4610 | 1.00 | 25.8 | 0.0477 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.393 | 0.300 | 0.307 | 0.0595 | 2.56 | 2.56 |
| 1 | 128 | 0.384 | 0.368 | 0.248 | 0.0683 | 3.25 | 2.68 |
| 2 | 128 | 0.493 | 0.340 | 0.167 | 0.0185 | 3.57 | 3.02 |
| 3 | 128 | 0.550 | 0.286 | 0.164 | 0.0211 | 4.05 | 3.12 |
| 4 | 128 | 0.443 | 0.223 | 0.334 | 0.0250 | 4.18 | 3.34 |
| 5 | 128 | 0.507 | 0.195 | 0.298 | 0.0269 | 4.36 | 3.60 |
| 6 | 128 | 0.701 | 0.129 | 0.170 | 0.0387 | 4.16 | 3.66 |
| 7 | 128 | 0.619 | 0.218 | 0.163 | 0.0260 | 4.16 | 3.72 |
| 8 | 128 | 0.665 | 0.200 | 0.135 | 0.0312 | 4.14 | 3.72 |
| 9 | 128 | 0.657 | 0.198 | 0.145 | 0.0288 | 4.04 | 3.70 |
| 10 | 128 | 0.641 | 0.197 | 0.161 | 0.0318 | 4.14 | 3.68 |
| 11 | 128 | 0.631 | 0.202 | 0.167 | 0.0298 | 4.12 | 3.68 |
| 12 | 128 | 0.634 | 0.191 | 0.176 | 0.0279 | 4.20 | 3.68 |
| 13 | 128 | 0.650 | 0.204 | 0.146 | 0.0281 | 4.19 | 3.67 |
| 14 | 128 | 0.650 | 0.207 | 0.143 | 0.0275 | 4.23 | 3.68 |
| 15 | 128 | 0.672 | 0.212 | 0.116 | 0.0246 | 4.28 | 3.70 |
| 16 | 128 | 0.615 | 0.191 | 0.194 | 0.0226 | 4.22 | 3.72 |
| 17 | 128 | 0.645 | 0.211 | 0.144 | 0.0198 | 4.24 | 3.78 |
| 18 | 128 | 0.685 | 0.208 | 0.107 | 0.0197 | 4.18 | 3.83 |
| 19 | 128 | 0.655 | 0.168 | 0.177 | 0.0188 | 4.26 | 3.88 |
| 20 | 128 | 0.708 | 0.170 | 0.122 | 0.0151 | 4.45 | 3.90 |
| 21 | 128 | 0.759 | 0.161 | 0.0801 | 0.0206 | 4.45 | 3.95 |
| 22 | 128 | 0.750 | 0.124 | 0.126 | 0.0219 | 4.54 | 4.06 |
| 23 | 128 | 0.729 | 0.0953 | 0.176 | 0.0230 | 4.60 | 4.13 |
| 24 | 128 | 0.699 | 0.0729 | 0.228 | 0.0172 | 4.61 | 4.18 |
| 25 | 128 | 0.753 | 0.0681 | 0.179 | 0.0156 | 4.68 | 4.23 |
| 26 | 128 | 0.736 | 0.0592 | 0.205 | 0.0133 | 4.72 | 4.28 |
| 27 | 128 | 0.747 | 0.0532 | 0.200 | 0.0140 | 4.76 | 4.32 |
| 28 | 128 | 0.734 | 0.0421 | 0.224 | 0.0167 | 4.76 | 4.38 |
| 29 | 128 | 0.696 | 0.0349 | 0.269 | 0.0131 | 4.79 | 4.41 |
| 30 | 128 | 0.656 | 0.0289 | 0.315 | 0.0139 | 4.82 | 4.46 |
| 31 | 128 | 0.661 | 0.0256 | 0.313 | 0.0234 | 4.79 | 4.50 |
| 32 | 128 | 0.699 | 0.0254 | 0.275 | 0.0263 | 4.87 | 4.58 |
| 33 | 128 | 0.634 | 0.0208 | 0.346 | 0.0207 | 4.72 | 4.61 |
| 34 | 128 | 0.379 | 0.0132 | 0.608 | 0.0459 | 4.48 | 4.57 |
| 35 | 128 | 0.635 | 0.00539 | 0.360 | 0.0403 | 3.35 | 4.40 |

## h. Anomalies

- the probe took 2530 of 24600 seconds, over the 10% allowed
