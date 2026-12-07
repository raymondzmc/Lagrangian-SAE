# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K1152-s42

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K1152-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 1152 against K 1152, +0.0%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.846 against train_kl_window_mean 0.918 over the last 10% of steps (-7.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.904 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.841 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.841 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1152 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1000: output_share_from_bypass at 90% of its final value
- step 1000: spike: one training batch at 9.61 nats against a mean of 1.13 before it
- step 1400: spike: one training batch at 6.63 nats against a mean of 1.35 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 3500: spike: one training batch at 3.53 nats against a mean of 0.979 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4700: best validation_kl on the probe batch: 0.834 nats
- step 5000: kept set never stops changing (final rate 0.362 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.27 | - | 1150 | 1.00 | 0 | 0 |
| 10 | 5.81 | 5.74 | 1150 | 1.00 | 0.172 | 0.00390 |
| 20 | 5.50 | 5.62 | 1150 | 1.00 | 0.429 | 0.0101 |
| 40 | 2.21 | 2.80 | 1150 | 1.00 | 1.12 | 0.0176 |
| 60 | 1.68 | 1.95 | 1150 | 1.00 | 1.90 | 0.0244 |
| 120 | 1.53 | 1.73 | 1150 | 1.00 | 4.57 | 0.0372 |
| 220 | 1.21 | 1.43 | 1150 | 1.00 | 6.90 | 0.0392 |
| 420 | 1.12 | 1.28 | 1150 | 1.00 | 10.1 | 0.0441 |
| 800 | 1.20 | 1.20 | 1150 | 1.00 | 14.8 | 0.0525 |
| 1450 | 3.47 | 4.46 | 1150 | 1.00 | 20.0 | 0.0968 |
| 2700 | 0.989 | 1.10 | 1150 | 1.00 | 24.1 | 0.0686 |
| 5000 | 0.841 | 0.909 | 1150 | 1.00 | 25.4 | 0.0670 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.322 | 0.397 | 0.281 | 0.207 | 2.41 | 2.41 |
| 1 | 32.0 | 0.297 | 0.520 | 0.184 | 0.0747 | 2.37 | 2.50 |
| 2 | 32.0 | 0.292 | 0.580 | 0.129 | 0.0883 | 2.88 | 2.40 |
| 3 | 32.0 | 0.469 | 0.379 | 0.152 | 0.0441 | 3.95 | 3.01 |
| 4 | 32.0 | 0.419 | 0.285 | 0.296 | 0.0336 | 3.87 | 3.31 |
| 5 | 32.0 | 0.478 | 0.252 | 0.271 | 0.0369 | 4.18 | 3.44 |
| 6 | 32.0 | 0.622 | 0.188 | 0.191 | 0.0623 | 4.12 | 3.52 |
| 7 | 32.0 | 0.601 | 0.251 | 0.148 | 0.0370 | 4.35 | 3.59 |
| 8 | 32.0 | 0.643 | 0.228 | 0.129 | 0.0421 | 4.13 | 3.58 |
| 9 | 32.0 | 0.624 | 0.230 | 0.146 | 0.0347 | 3.92 | 3.57 |
| 10 | 32.0 | 0.614 | 0.225 | 0.162 | 0.0410 | 4.04 | 3.57 |
| 11 | 32.0 | 0.604 | 0.225 | 0.171 | 0.0434 | 4.14 | 3.53 |
| 12 | 32.0 | 0.608 | 0.210 | 0.183 | 0.0402 | 4.06 | 3.56 |
| 13 | 32.0 | 0.622 | 0.228 | 0.151 | 0.0341 | 3.85 | 3.52 |
| 14 | 32.0 | 0.619 | 0.227 | 0.154 | 0.0364 | 4.17 | 3.52 |
| 15 | 32.0 | 0.636 | 0.236 | 0.128 | 0.0303 | 4.19 | 3.53 |
| 16 | 32.0 | 0.585 | 0.214 | 0.201 | 0.0264 | 3.75 | 3.55 |
| 17 | 32.0 | 0.605 | 0.241 | 0.155 | 0.0271 | 4.13 | 3.65 |
| 18 | 32.0 | 0.645 | 0.235 | 0.120 | 0.0269 | 4.15 | 3.69 |
| 19 | 32.0 | 0.605 | 0.198 | 0.198 | 0.0240 | 4.08 | 3.74 |
| 20 | 32.0 | 0.671 | 0.197 | 0.132 | 0.0222 | 4.37 | 3.76 |
| 21 | 32.0 | 0.720 | 0.188 | 0.0917 | 0.0256 | 4.44 | 3.82 |
| 22 | 32.0 | 0.721 | 0.142 | 0.137 | 0.0322 | 4.61 | 3.97 |
| 23 | 32.0 | 0.700 | 0.109 | 0.191 | 0.0328 | 4.78 | 4.04 |
| 24 | 32.0 | 0.664 | 0.0881 | 0.248 | 0.0282 | 4.79 | 4.14 |
| 25 | 32.0 | 0.715 | 0.0860 | 0.199 | 0.0239 | 4.89 | 4.24 |
| 26 | 32.0 | 0.690 | 0.0786 | 0.231 | 0.0241 | 4.96 | 4.32 |
| 27 | 32.0 | 0.696 | 0.0743 | 0.230 | 0.0265 | 4.93 | 4.41 |
| 28 | 32.0 | 0.671 | 0.0638 | 0.265 | 0.0288 | 4.94 | 4.50 |
| 29 | 32.0 | 0.631 | 0.0542 | 0.315 | 0.0271 | 4.95 | 4.56 |
| 30 | 32.0 | 0.576 | 0.0475 | 0.377 | 0.0275 | 4.95 | 4.62 |
| 31 | 32.0 | 0.574 | 0.0436 | 0.382 | 0.0393 | 4.84 | 4.67 |
| 32 | 32.0 | 0.614 | 0.0431 | 0.343 | 0.0349 | 4.96 | 4.80 |
| 33 | 32.0 | 0.539 | 0.0341 | 0.427 | 0.0365 | 4.57 | 4.84 |
| 34 | 32.0 | 0.291 | 0.0189 | 0.691 | 0.0817 | 4.05 | 4.78 |
| 35 | 32.0 | 0.541 | 0.00799 | 0.451 | 0.160 | 2.83 | 4.54 |

## h. Anomalies

- layer 0 alone costs 0.207 nats, 5.96 times the median layer
- the probe took 2540 of 24600 seconds, over the 10% allowed
- layers whose output is more than half bypass: [1, 2]
