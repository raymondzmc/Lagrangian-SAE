# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s1

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s1
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2289 against K 2304, -0.6%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.67% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.655 against train_kl_window_mean 0.695 over the last 10% of steps (-5.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.696 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.631 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.641 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2289 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 220: spike: one training batch at 4.73 nats against a mean of 1.21 before it
- step 1550: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3000: spike: one training batch at 3.11 nats against a mean of 0.901 before it
- step 3950: spike: one training batch at 2.55 nats against a mean of 0.760 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.634 nats
- step 4800: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.357 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.02 | - | 2090 | 0.512 | 0 | 0 |
| 10 | 5.41 | 5.70 | 2860 | 0.606 | 0.157 | 0.00334 |
| 20 | 3.36 | 4.29 | 3070 | 0.600 | 0.447 | 0.00866 |
| 40 | 1.18 | 1.45 | 2720 | 0.675 | 1.08 | 0.0141 |
| 60 | 1.01 | 1.17 | 2200 | 0.698 | 1.66 | 0.0190 |
| 120 | 0.896 | 0.975 | 2340 | 0.705 | 3.61 | 0.0239 |
| 220 | 1.56 | 1.75 | 2530 | 0.697 | 6.68 | 0.0388 |
| 420 | 0.989 | 0.991 | 2180 | 0.685 | 10.9 | 0.0398 |
| 800 | 0.822 | 0.921 | 2210 | 0.682 | 14.7 | 0.0434 |
| 1450 | 0.832 | 0.858 | 2260 | 0.673 | 19.1 | 0.0482 |
| 2700 | 0.725 | 0.805 | 2270 | 0.679 | 24.5 | 0.0555 |
| 5000 | 0.641 | 0.697 | 2290 | 0.663 | 25.8 | 0.0562 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.0 | 0.319 | 0.414 | 0.267 | 0.223 | 3.53 | 3.38 |
| 1 | 72.0 | 0.340 | 0.473 | 0.187 | 0.103 | 3.49 | 2.86 |
| 2 | 69.8 | 0.441 | 0.397 | 0.162 | 0.0277 | 3.22 | 2.93 |
| 3 | 71.3 | 0.525 | 0.310 | 0.165 | 0.0283 | 3.81 | 3.03 |
| 4 | 71.2 | 0.429 | 0.243 | 0.328 | 0.0317 | 4.05 | 3.25 |
| 5 | 67.4 | 0.496 | 0.212 | 0.292 | 0.0348 | 4.21 | 3.42 |
| 6 | 64.3 | 0.532 | 0.201 | 0.267 | 0.0460 | 4.13 | 3.47 |
| 7 | 63.1 | 0.615 | 0.226 | 0.159 | 0.0282 | 4.19 | 3.56 |
| 8 | 62.3 | 0.659 | 0.210 | 0.131 | 0.0376 | 4.14 | 3.58 |
| 9 | 63.2 | 0.645 | 0.206 | 0.150 | 0.0350 | 4.02 | 3.57 |
| 10 | 62.8 | 0.628 | 0.207 | 0.164 | 0.0366 | 4.13 | 3.53 |
| 11 | 62.3 | 0.621 | 0.210 | 0.169 | 0.0358 | 4.13 | 3.52 |
| 12 | 62.1 | 0.619 | 0.202 | 0.179 | 0.0386 | 4.14 | 3.52 |
| 13 | 61.7 | 0.632 | 0.218 | 0.150 | 0.0334 | 4.11 | 3.52 |
| 14 | 62.6 | 0.630 | 0.223 | 0.147 | 0.0331 | 4.25 | 3.53 |
| 15 | 62.6 | 0.654 | 0.226 | 0.121 | 0.0341 | 4.25 | 3.54 |
| 16 | 63.9 | 0.601 | 0.208 | 0.191 | 0.0275 | 4.21 | 3.57 |
| 17 | 61.2 | 0.625 | 0.230 | 0.144 | 0.0290 | 4.24 | 3.64 |
| 18 | 62.8 | 0.662 | 0.226 | 0.113 | 0.0293 | 4.14 | 3.66 |
| 19 | 62.4 | 0.635 | 0.183 | 0.181 | 0.0270 | 4.19 | 3.71 |
| 20 | 62.0 | 0.691 | 0.185 | 0.124 | 0.0241 | 4.44 | 3.75 |
| 21 | 62.7 | 0.739 | 0.174 | 0.0871 | 0.0301 | 4.45 | 3.79 |
| 22 | 61.2 | 0.737 | 0.133 | 0.130 | 0.0364 | 4.57 | 3.94 |
| 23 | 60.2 | 0.716 | 0.102 | 0.181 | 0.0369 | 4.66 | 4.03 |
| 24 | 60.1 | 0.680 | 0.0806 | 0.239 | 0.0292 | 4.62 | 4.09 |
| 25 | 61.9 | 0.735 | 0.0768 | 0.189 | 0.0269 | 4.72 | 4.17 |
| 26 | 63.2 | 0.717 | 0.0676 | 0.215 | 0.0261 | 4.78 | 4.24 |
| 27 | 62.6 | 0.723 | 0.0635 | 0.213 | 0.0270 | 4.81 | 4.33 |
| 28 | 63.0 | 0.709 | 0.0520 | 0.239 | 0.0294 | 4.82 | 4.39 |
| 29 | 62.5 | 0.670 | 0.0433 | 0.287 | 0.0236 | 4.81 | 4.45 |
| 30 | 60.2 | 0.623 | 0.0368 | 0.340 | 0.0254 | 4.84 | 4.50 |
| 31 | 60.7 | 0.628 | 0.0337 | 0.339 | 0.0343 | 4.79 | 4.55 |
| 32 | 62.5 | 0.667 | 0.0333 | 0.300 | 0.0309 | 4.88 | 4.65 |
| 33 | 62.0 | 0.593 | 0.0272 | 0.379 | 0.0281 | 4.63 | 4.69 |
| 34 | 67.1 | 0.339 | 0.0154 | 0.645 | 0.0574 | 4.39 | 4.64 |
| 35 | 71.1 | 0.597 | 0.00629 | 0.396 | 0.107 | 3.05 | 4.48 |

## h. Anomalies

- layer 0 alone costs 0.223 nats, 7.01 times the median layer
- the probe took 2690 of 25200 seconds, over the 10% allowed
