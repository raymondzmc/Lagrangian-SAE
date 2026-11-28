# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 0af6d83547
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 256 neurons a layer (K = 7,168, 4.17% of a layer) in place of 128; the rate is 128's, not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 3584.0 -> 7168.0
  - trainable.mask.k: [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1... -> [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 2...

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the correction at 256 a layer on Qwen3-1.7B, seed 42. No new method.

**Predictions**

- below the run at 128 a layer (0.4049); under-trained

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.79% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.276 against train_kl_window_mean 0.298 over the last 10% of steps (-7.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.295 | 0.295 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.273 | 0.273 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.273 | 0.273 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 0.927 nats against a mean of 0.394 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.772 nats against a mean of 0.352 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.681 nats against a mean of 0.329 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.269 nats
- step 5000: kept set never stops changing (final rate 0.211 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.17 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.909 | 1.16 | 7170 | 1.00 | 0.0952 | 0.000534 |
| 20 | 0.775 | 0.851 | 7170 | 1.00 | 0.256 | 0.00131 |
| 40 | 0.563 | 0.649 | 7170 | 1.00 | 0.558 | 0.00245 |
| 60 | 0.495 | 0.558 | 7170 | 1.00 | 0.869 | 0.00335 |
| 120 | 0.431 | 0.437 | 7170 | 1.00 | 1.80 | 0.00493 |
| 220 | 0.377 | 0.422 | 7170 | 1.00 | 2.97 | 0.00620 |
| 420 | 0.379 | 0.386 | 7170 | 1.00 | 4.52 | 0.00758 |
| 800 | 0.365 | 0.386 | 7170 | 1.00 | 6.81 | 0.00944 |
| 1450 | 0.329 | 0.366 | 7170 | 1.00 | 9.03 | 0.0108 |
| 2700 | 0.319 | 0.326 | 7170 | 1.00 | 11.1 | 0.0121 |
| 5000 | 0.273 | 0.295 | 7170 | 1.00 | 11.6 | 0.0124 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.605 | 0.164 | 0.231 | 0.0371 | 1.70 | 1.63 |
| 1 | 256 | 0.496 | 0.146 | 0.358 | 0.0403 | 2.01 | 1.90 |
| 2 | 256 | 0.615 | 0.156 | 0.228 | 0.0402 | 2.18 | 1.93 |
| 3 | 256 | 0.549 | 0.115 | 0.336 | 0.0471 | 2.18 | 1.96 |
| 4 | 256 | 0.663 | 0.129 | 0.207 | 0.0422 | 2.16 | 1.97 |
| 5 | 256 | 0.723 | 0.121 | 0.157 | 0.0447 | 2.13 | 1.96 |
| 6 | 256 | 0.752 | 0.118 | 0.131 | 0.0367 | 2.17 | 1.99 |
| 7 | 256 | 0.734 | 0.115 | 0.151 | 0.0315 | 2.17 | 2.00 |
| 8 | 256 | 0.754 | 0.110 | 0.136 | 0.0258 | 2.21 | 2.01 |
| 9 | 256 | 0.716 | 0.0949 | 0.189 | 0.0238 | 2.16 | 2.03 |
| 10 | 256 | 0.642 | 0.0704 | 0.287 | 0.0218 | 2.17 | 2.06 |
| 11 | 256 | 0.754 | 0.0760 | 0.170 | 0.0172 | 2.20 | 2.07 |
| 12 | 256 | 0.780 | 0.0751 | 0.145 | 0.0182 | 2.22 | 2.08 |
| 13 | 256 | 0.780 | 0.0747 | 0.145 | 0.0123 | 2.25 | 2.11 |
| 14 | 256 | 0.803 | 0.0665 | 0.131 | 0.0119 | 2.24 | 2.13 |
| 15 | 256 | 0.767 | 0.0604 | 0.173 | 0.0130 | 2.25 | 2.18 |
| 16 | 256 | 0.826 | 0.0368 | 0.137 | 0.0165 | 2.24 | 2.22 |
| 17 | 256 | 0.766 | 0.0289 | 0.205 | 0.00898 | 2.29 | 2.23 |
| 18 | 256 | 0.776 | 0.0241 | 0.200 | 0.00943 | 2.27 | 2.26 |
| 19 | 256 | 0.787 | 0.0163 | 0.197 | 0.0107 | 2.25 | 2.27 |
| 20 | 256 | 0.728 | 0.0118 | 0.261 | 0.00705 | 2.25 | 2.28 |
| 21 | 256 | 0.727 | 0.00901 | 0.264 | 0.00573 | 2.28 | 2.27 |
| 22 | 256 | 0.690 | 0.00712 | 0.303 | 0.00401 | 2.28 | 2.26 |
| 23 | 256 | 0.694 | 0.00659 | 0.299 | 0.00390 | 2.33 | 2.25 |
| 24 | 256 | 0.619 | 0.00462 | 0.377 | 0.00609 | 2.31 | 2.26 |
| 25 | 256 | 0.627 | 0.00382 | 0.369 | 0.0105 | 2.32 | 2.27 |
| 26 | 256 | 0.512 | 0.00308 | 0.485 | 0.0143 | 2.21 | 2.26 |
| 27 | 256 | 0.416 | 0.000971 | 0.583 | 0.0130 | 1.65 | 2.14 |

## h. Anomalies

- none flagged
