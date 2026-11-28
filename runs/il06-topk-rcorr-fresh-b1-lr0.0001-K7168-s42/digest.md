# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 256 neurons a layer (K = 7168) in place of 64; the rate 1e-4 is not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 7168.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 2...

## b. Hypothesis and predictions

**Hypothesis**

Reference at 256 a layer, where done asks only that the method be not worse on average.

**Predictions**

- near the old-text run of wave 1 (0.2555)

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.09% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.250 against train_kl_window_mean 0.257 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.261 | 0.261 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.247 | 0.247 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.247 | 0.247 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 850: spike: one training batch at 1.52 nats against a mean of 0.435 before it
- step 1100: output_share_from_bypass at 90% of its final value
- step 1100: spike: one training batch at 2.57 nats against a mean of 0.412 before it
- step 1950: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 2400: spike: one training batch at 1.15 nats against a mean of 0.354 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.244 nats
- step 5000: kept set never stops changing (final rate 0.168 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.757 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.607 | 0.692 | 7170 | 1.00 | 0.150 | 0.00284 |
| 20 | 0.517 | 0.608 | 7170 | 1.00 | 0.347 | 0.00574 |
| 40 | 0.421 | 0.459 | 7170 | 1.00 | 0.769 | 0.0101 |
| 60 | 0.381 | 0.404 | 7170 | 1.00 | 1.21 | 0.0127 |
| 120 | 0.393 | 0.416 | 7170 | 1.00 | 2.99 | 0.0201 |
| 220 | 0.428 | 0.465 | 7170 | 1.00 | 5.11 | 0.0273 |
| 420 | 0.387 | 0.395 | 7170 | 1.00 | 7.64 | 0.0340 |
| 800 | 0.390 | 0.435 | 7170 | 1.00 | 11.0 | 0.0437 |
| 1450 | 0.388 | 0.383 | 7170 | 1.00 | 14.6 | 0.0541 |
| 2700 | 0.307 | 0.324 | 7170 | 1.00 | 17.2 | 0.0585 |
| 5000 | 0.247 | 0.257 | 7170 | 1.00 | 17.7 | 0.0594 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.461 | 0.369 | 0.170 | 0.106 | 3.50 | 2.79 |
| 1 | 256 | 0.468 | 0.306 | 0.227 | 0.126 | 3.46 | 2.76 |
| 2 | 256 | 0.503 | 0.286 | 0.211 | 0.0911 | 3.44 | 2.82 |
| 3 | 256 | 0.565 | 0.249 | 0.186 | 0.0672 | 3.42 | 2.89 |
| 4 | 256 | 0.621 | 0.247 | 0.133 | 0.0562 | 3.32 | 2.97 |
| 5 | 256 | 0.626 | 0.247 | 0.126 | 0.0511 | 3.36 | 2.94 |
| 6 | 256 | 0.670 | 0.237 | 0.0929 | 0.0457 | 3.50 | 3.01 |
| 7 | 256 | 0.657 | 0.228 | 0.115 | 0.0341 | 3.51 | 3.05 |
| 8 | 256 | 0.660 | 0.225 | 0.115 | 0.0290 | 3.59 | 3.05 |
| 9 | 256 | 0.654 | 0.204 | 0.142 | 0.0256 | 3.44 | 3.08 |
| 10 | 256 | 0.617 | 0.184 | 0.199 | 0.0286 | 3.37 | 3.09 |
| 11 | 256 | 0.679 | 0.182 | 0.139 | 0.0204 | 3.38 | 3.10 |
| 12 | 256 | 0.674 | 0.176 | 0.150 | 0.0195 | 3.40 | 3.11 |
| 13 | 256 | 0.680 | 0.180 | 0.140 | 0.0159 | 3.42 | 3.14 |
| 14 | 256 | 0.693 | 0.166 | 0.141 | 0.0170 | 3.40 | 3.18 |
| 15 | 256 | 0.662 | 0.150 | 0.188 | 0.0213 | 3.40 | 3.27 |
| 16 | 256 | 0.739 | 0.111 | 0.150 | 0.0230 | 3.26 | 3.35 |
| 17 | 256 | 0.728 | 0.101 | 0.171 | 0.0168 | 3.43 | 3.40 |
| 18 | 256 | 0.740 | 0.0899 | 0.170 | 0.0146 | 3.40 | 3.41 |
| 19 | 256 | 0.742 | 0.0680 | 0.190 | 0.0171 | 3.31 | 3.48 |
| 20 | 256 | 0.711 | 0.0562 | 0.233 | 0.0130 | 3.20 | 3.48 |
| 21 | 256 | 0.689 | 0.0388 | 0.272 | 0.0116 | 3.15 | 3.44 |
| 22 | 256 | 0.651 | 0.0342 | 0.315 | 0.00802 | 3.21 | 3.38 |
| 23 | 256 | 0.667 | 0.0326 | 0.301 | 0.00859 | 3.33 | 3.36 |
| 24 | 256 | 0.616 | 0.0260 | 0.358 | 0.00883 | 3.36 | 3.39 |
| 25 | 256 | 0.640 | 0.0272 | 0.333 | 0.0101 | 3.40 | 3.48 |
| 26 | 256 | 0.641 | 0.0265 | 0.332 | 0.0174 | 3.21 | 3.55 |
| 27 | 256 | 0.427 | 0.0117 | 0.561 | 0.0348 | 2.52 | 3.37 |

## h. Anomalies

- layer 1 alone costs 0.126 nats, 5.94 times the median layer
