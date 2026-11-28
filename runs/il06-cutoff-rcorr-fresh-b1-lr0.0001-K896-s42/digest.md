# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 32 neurons a layer on average (K = 896) in place of 64; the correction at 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - trainable.mask.initial_active: 1792.0 -> 896.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 32 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.5481) and the kept form (0.4619 at kernel width 0.2)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 1637 against K 896.0, +82.8%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.86% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.406 against train_kl_window_mean 0.412 over the last 10% of steps (-1.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.531 | 0.548 [-3.1%] | - | 0.462 [+14.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.523 | 0.529 [-1.3%] | - | 0.451 [+15.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.402 | 0.529 [-24.1%] | - | 0.452 [-11.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1637 | 896.0 | - | 878.5 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 950: spike: one training batch at 1.73 nats against a mean of 0.677 before it
- step 1750: spike: one training batch at 1.36 nats against a mean of 0.515 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2300: output_share_from_bypass at 90% of its final value
- step 2450: bypass matrix at 90% of its final norm
- step 3400: spike: one training batch at 1.03 nats against a mean of 0.440 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.399 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.210 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.42 | - | 1050 | 0.618 | 0 | 0 |
| 10 | 2.99 | 3.24 | 1300 | 0.597 | 0.157 | 0.00376 |
| 20 | 2.09 | 2.22 | 1440 | 0.566 | 0.411 | 0.00882 |
| 40 | 1.15 | 1.23 | 1440 | 0.569 | 0.880 | 0.0166 |
| 60 | 0.933 | 0.957 | 1440 | 0.569 | 1.24 | 0.0193 |
| 120 | 0.753 | 0.789 | 1480 | 0.552 | 2.51 | 0.0246 |
| 220 | 0.690 | 0.707 | 1520 | 0.543 | 4.14 | 0.0303 |
| 420 | 0.631 | 0.623 | 1550 | 0.534 | 6.28 | 0.0368 |
| 800 | 0.545 | 0.588 | 1670 | 0.504 | 9.23 | 0.0448 |
| 1450 | 0.515 | 0.543 | 1900 | 0.455 | 13.3 | 0.0543 |
| 2700 | 0.451 | 0.488 | 1850 | 0.465 | 16.5 | 0.0629 |
| 5000 | 0.402 | 0.415 | 1640 | 0.503 | 17.5 | 0.0680 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.455 | 0.342 | 0.204 | 0.0984 | 2.45 | 1.99 |
| 1 | 45.6 | 0.431 | 0.297 | 0.271 | 0.0776 | 2.82 | 2.25 |
| 2 | 46.1 | 0.452 | 0.306 | 0.242 | 0.0810 | 3.08 | 2.50 |
| 3 | 45.0 | 0.533 | 0.258 | 0.209 | 0.0749 | 3.29 | 2.64 |
| 4 | 53.2 | 0.599 | 0.255 | 0.147 | 0.0690 | 3.29 | 2.65 |
| 5 | 52.0 | 0.594 | 0.258 | 0.148 | 0.0661 | 3.26 | 2.59 |
| 6 | 56.2 | 0.652 | 0.243 | 0.105 | 0.0604 | 3.44 | 2.63 |
| 7 | 48.4 | 0.639 | 0.231 | 0.129 | 0.0459 | 3.41 | 2.66 |
| 8 | 46.0 | 0.635 | 0.231 | 0.134 | 0.0410 | 3.43 | 2.63 |
| 9 | 40.3 | 0.613 | 0.217 | 0.169 | 0.0410 | 3.27 | 2.67 |
| 10 | 39.4 | 0.552 | 0.204 | 0.244 | 0.0415 | 3.14 | 2.76 |
| 11 | 38.3 | 0.600 | 0.220 | 0.180 | 0.0369 | 3.13 | 2.81 |
| 12 | 36.7 | 0.597 | 0.216 | 0.187 | 0.0339 | 3.15 | 2.84 |
| 13 | 40.0 | 0.609 | 0.213 | 0.178 | 0.0282 | 3.21 | 2.91 |
| 14 | 42.1 | 0.620 | 0.201 | 0.178 | 0.0296 | 3.19 | 2.95 |
| 15 | 42.1 | 0.585 | 0.186 | 0.229 | 0.0367 | 3.17 | 3.10 |
| 16 | 44.2 | 0.663 | 0.146 | 0.191 | 0.0518 | 3.29 | 3.29 |
| 17 | 49.2 | 0.682 | 0.115 | 0.203 | 0.0343 | 3.62 | 3.35 |
| 18 | 48.2 | 0.677 | 0.110 | 0.212 | 0.0375 | 3.58 | 3.56 |
| 19 | 44.7 | 0.668 | 0.0913 | 0.241 | 0.0499 | 3.48 | 3.77 |
| 20 | 53.6 | 0.645 | 0.0759 | 0.280 | 0.0376 | 3.54 | 3.85 |
| 21 | 54.1 | 0.632 | 0.0575 | 0.310 | 0.0329 | 3.48 | 3.91 |
| 22 | 79.9 | 0.610 | 0.0488 | 0.341 | 0.0196 | 3.54 | 3.87 |
| 23 | 103 | 0.638 | 0.0439 | 0.318 | 0.0142 | 3.66 | 3.81 |
| 24 | 120 | 0.590 | 0.0342 | 0.376 | 0.0120 | 3.64 | 3.85 |
| 25 | 144 | 0.600 | 0.0348 | 0.365 | 0.0121 | 3.70 | 3.98 |
| 26 | 127 | 0.593 | 0.0336 | 0.373 | 0.0243 | 3.53 | 4.15 |
| 27 | 65.5 | 0.422 | 0.0147 | 0.563 | 0.0478 | 2.57 | 4.07 |

## h. Anomalies

- layers keeping over three times the uniform count (32.0): [23, 24, 25, 26]
- the mask needs a scale of 1.39 on its selection numbers to keep exactly K
