# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s0

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s0
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The cut-off baseline's second and third seed at 64 a layer, at 1e-4 (the rate both other arms use on this model; if the grid on seed 42 picks another rate for this arm, these two are run again at it).

**Predictions**

- within 3% of seed 42
- between this seed's top-k with the correction and the kept form

## c. Health flags

- reached the count: no (active_count 2829 against K 1792, +57.9%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.13% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.324 against train_kl_window_mean 0.337 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.406 | 0.434 [-6.3%] | - | 0.367 [+10.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.385 | 0.424 [-9.2%] | - | 0.358 [+7.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.326 | 0.424 [-23.1%] | - | 0.360 [-9.5%] |
| active_count, final step (neurons per token; nearer K is better) | 2829 | 1792 | - | 1757 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1500: spike: one training batch at 1.47 nats against a mean of 0.450 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2100: spike: one training batch at 1.23 nats against a mean of 0.407 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2700: spike: one training batch at 1.87 nats against a mean of 0.417 before it
- step 4650: best validation_kl on the probe batch: 0.319 nats
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.197 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 1970 | 0.670 | 0 | 0 |
| 10 | 2.31 | 2.17 | 2360 | 0.656 | 0.165 | 0.00351 |
| 20 | 1.40 | 1.47 | 2440 | 0.652 | 0.412 | 0.00810 |
| 40 | 0.801 | 0.942 | 2510 | 0.646 | 0.850 | 0.0141 |
| 60 | 0.702 | 0.756 | 2510 | 0.645 | 1.24 | 0.0171 |
| 120 | 0.626 | 0.660 | 2660 | 0.625 | 2.59 | 0.0228 |
| 220 | 0.540 | 0.546 | 2670 | 0.618 | 4.25 | 0.0276 |
| 420 | 0.524 | 0.497 | 2890 | 0.587 | 6.82 | 0.0355 |
| 800 | 0.466 | 0.462 | 2920 | 0.578 | 9.39 | 0.0408 |
| 1450 | 0.433 | 0.450 | 3040 | 0.560 | 12.6 | 0.0490 |
| 2700 | 0.385 | 0.439 | 3210 | 0.536 | 16.2 | 0.0573 |
| 5000 | 0.326 | 0.328 | 2830 | 0.581 | 16.9 | 0.0606 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 63.7 | 0.472 | 0.327 | 0.201 | 0.0849 | 2.40 | 1.98 |
| 1 | 83.1 | 0.441 | 0.294 | 0.265 | 0.0683 | 2.99 | 2.38 |
| 2 | 81.9 | 0.480 | 0.303 | 0.218 | 0.0751 | 3.23 | 2.58 |
| 3 | 80.3 | 0.545 | 0.249 | 0.206 | 0.0654 | 3.29 | 2.67 |
| 4 | 88.3 | 0.607 | 0.246 | 0.147 | 0.0606 | 3.21 | 2.71 |
| 5 | 88.0 | 0.609 | 0.246 | 0.145 | 0.0576 | 3.17 | 2.65 |
| 6 | 90.4 | 0.661 | 0.236 | 0.103 | 0.0544 | 3.37 | 2.72 |
| 7 | 80.4 | 0.650 | 0.224 | 0.126 | 0.0398 | 3.29 | 2.74 |
| 8 | 79.2 | 0.647 | 0.226 | 0.128 | 0.0354 | 3.33 | 2.71 |
| 9 | 74.9 | 0.634 | 0.205 | 0.161 | 0.0340 | 3.17 | 2.72 |
| 10 | 75.4 | 0.583 | 0.189 | 0.227 | 0.0361 | 3.09 | 2.78 |
| 11 | 76.2 | 0.641 | 0.196 | 0.162 | 0.0315 | 3.17 | 2.80 |
| 12 | 77.8 | 0.635 | 0.192 | 0.173 | 0.0290 | 3.19 | 2.82 |
| 13 | 81.2 | 0.648 | 0.191 | 0.161 | 0.0240 | 3.24 | 2.87 |
| 14 | 84.9 | 0.658 | 0.178 | 0.164 | 0.0248 | 3.23 | 2.91 |
| 15 | 83.9 | 0.623 | 0.167 | 0.211 | 0.0303 | 3.18 | 3.01 |
| 16 | 87.8 | 0.712 | 0.122 | 0.166 | 0.0389 | 3.12 | 3.13 |
| 17 | 90.9 | 0.707 | 0.102 | 0.191 | 0.0275 | 3.33 | 3.16 |
| 18 | 92.5 | 0.707 | 0.0992 | 0.194 | 0.0293 | 3.36 | 3.37 |
| 19 | 88.4 | 0.702 | 0.0787 | 0.219 | 0.0379 | 3.29 | 3.53 |
| 20 | 97.8 | 0.676 | 0.0654 | 0.259 | 0.0278 | 3.28 | 3.59 |
| 21 | 105 | 0.662 | 0.0470 | 0.291 | 0.0229 | 3.23 | 3.60 |
| 22 | 136 | 0.630 | 0.0400 | 0.330 | 0.0131 | 3.28 | 3.53 |
| 23 | 154 | 0.653 | 0.0361 | 0.311 | 0.00990 | 3.36 | 3.47 |
| 24 | 174 | 0.601 | 0.0283 | 0.371 | 0.00889 | 3.34 | 3.48 |
| 25 | 198 | 0.623 | 0.0303 | 0.346 | 0.00869 | 3.38 | 3.56 |
| 26 | 192 | 0.629 | 0.0270 | 0.344 | 0.0162 | 3.24 | 3.65 |
| 27 | 123 | 0.434 | 0.0121 | 0.554 | 0.0314 | 2.53 | 3.57 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [25]
- the mask needs a scale of 1.31 on its selection numbers to keep exactly K
