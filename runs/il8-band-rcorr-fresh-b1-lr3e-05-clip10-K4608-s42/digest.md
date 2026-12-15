# Digest: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42

## a. Header

- run: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 18335 against K 4608, +297.9%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.41% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.471 against train_kl_window_mean 0.521 over the last 10% of steps (-9.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.775 | - | - | 0.542 [+43.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.996 | - | - | 0.488 [+103.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.459 | - | - | 0.478 [-3.9%] |
| active_count, final step (neurons per token; nearer K is better) | 18335 | - | - | 4568 |
| trained numbers (count) | 1208107008 | - | - | 1208549376 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1300: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 2.23 nats against a mean of 0.704 before it
- step 1750: spike: one training batch at 1.98 nats against a mean of 0.754 before it
- step 2000: re-mixing matrix at 90% of its final change
- step 2000: bypass matrix at 90% of its final norm
- step 2500: spike: one training batch at 1.81 nats against a mean of 0.654 before it
- step 5000: best validation_kl on the probe batch: 0.459 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.286 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.00 | - | 9260 | 0.110 | 0 | 0 |
| 10 | 6.12 | 6.11 | 9640 | 0.130 | 0.178 | 0.00700 |
| 20 | 5.34 | 5.61 | 12400 | 0.143 | 0.480 | 0.0152 |
| 40 | 1.70 | 2.28 | 10900 | 0.225 | 1.27 | 0.0194 |
| 60 | 1.10 | 1.19 | 10600 | 0.235 | 2.35 | 0.0240 |
| 120 | 0.875 | 0.973 | 12800 | 0.223 | 6.20 | 0.0349 |
| 220 | 0.724 | 0.901 | 13100 | 0.224 | 9.94 | 0.0422 |
| 420 | 0.690 | 0.807 | 13900 | 0.221 | 13.8 | 0.0469 |
| 800 | 0.688 | 0.752 | 16100 | 0.198 | 18.5 | 0.0547 |
| 1450 | 0.640 | 0.718 | 17600 | 0.188 | 23.6 | 0.0603 |
| 2700 | 0.660 | 0.618 | 19000 | 0.172 | 28.0 | 0.0660 |
| 5000 | 0.459 | 0.514 | 18300 | 0.167 | 29.0 | 0.0664 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 118 | 0.298 | 0.435 | 0.266 | 0.0850 | 4.31 | 4.27 |
| 1 | 2000 | 0.344 | 0.418 | 0.238 | 0.0470 | 4.55 | 3.73 |
| 2 | 3030 | 0.456 | 0.374 | 0.170 | 0.0522 | 4.53 | 3.71 |
| 3 | 1530 | 0.522 | 0.322 | 0.156 | 0.0271 | 4.71 | 3.77 |
| 4 | 846 | 0.449 | 0.257 | 0.294 | 0.0334 | 4.84 | 3.92 |
| 5 | 259 | 0.504 | 0.223 | 0.272 | 0.0286 | 4.84 | 4.03 |
| 6 | 208 | 0.553 | 0.215 | 0.232 | 0.0400 | 4.75 | 4.08 |
| 7 | 200 | 0.609 | 0.243 | 0.148 | 0.0236 | 4.83 | 4.14 |
| 8 | 201 | 0.654 | 0.224 | 0.123 | 0.0308 | 4.76 | 4.17 |
| 9 | 217 | 0.634 | 0.227 | 0.139 | 0.0276 | 4.71 | 4.18 |
| 10 | 255 | 0.621 | 0.225 | 0.154 | 0.0327 | 4.82 | 4.17 |
| 11 | 289 | 0.615 | 0.227 | 0.158 | 0.0315 | 4.82 | 4.16 |
| 12 | 335 | 0.616 | 0.220 | 0.164 | 0.0295 | 4.86 | 4.17 |
| 13 | 385 | 0.647 | 0.220 | 0.133 | 0.0272 | 4.92 | 4.16 |
| 14 | 438 | 0.652 | 0.224 | 0.124 | 0.0272 | 4.96 | 4.18 |
| 15 | 510 | 0.681 | 0.219 | 0.101 | 0.0258 | 5.00 | 4.18 |
| 16 | 545 | 0.629 | 0.200 | 0.171 | 0.0221 | 4.97 | 4.21 |
| 17 | 580 | 0.670 | 0.206 | 0.124 | 0.0204 | 4.96 | 4.24 |
| 18 | 576 | 0.701 | 0.203 | 0.0960 | 0.0207 | 4.84 | 4.26 |
| 19 | 557 | 0.671 | 0.167 | 0.162 | 0.0189 | 4.75 | 4.27 |
| 20 | 542 | 0.717 | 0.171 | 0.113 | 0.0175 | 4.87 | 4.30 |
| 21 | 514 | 0.764 | 0.161 | 0.0751 | 0.0216 | 4.87 | 4.35 |
| 22 | 500 | 0.751 | 0.127 | 0.121 | 0.0236 | 4.86 | 4.45 |
| 23 | 428 | 0.727 | 0.101 | 0.172 | 0.0263 | 4.90 | 4.54 |
| 24 | 399 | 0.698 | 0.0781 | 0.224 | 0.0192 | 4.93 | 4.58 |
| 25 | 375 | 0.749 | 0.0744 | 0.177 | 0.0255 | 4.98 | 4.63 |
| 26 | 340 | 0.725 | 0.0671 | 0.208 | 0.0165 | 5.01 | 4.67 |
| 27 | 322 | 0.734 | 0.0615 | 0.205 | 0.0170 | 5.05 | 4.72 |
| 28 | 303 | 0.713 | 0.0519 | 0.235 | 0.0184 | 5.05 | 4.77 |
| 29 | 261 | 0.666 | 0.0464 | 0.287 | 0.0152 | 5.03 | 4.81 |
| 30 | 244 | 0.620 | 0.0409 | 0.339 | 0.0154 | 5.07 | 4.84 |
| 31 | 224 | 0.622 | 0.0375 | 0.341 | 0.0178 | 5.06 | 4.87 |
| 32 | 209 | 0.660 | 0.0367 | 0.303 | 0.0205 | 5.09 | 4.99 |
| 33 | 199 | 0.592 | 0.0290 | 0.379 | 0.0192 | 4.93 | 5.04 |
| 34 | 198 | 0.319 | 0.0172 | 0.664 | 0.0389 | 4.75 | 5.13 |
| 35 | 201 | 0.249 | 0.0130 | 0.738 | 0.103 | 3.66 | 4.97 |

## h. Anomalies

- layers keeping over three times the uniform count (128): [1, 2, 3, 4, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24]
- the mask needs a scale of 1.92 on its selection numbers to keep exactly K
- the probe took 1070 of 3590 seconds, over the 10% allowed
