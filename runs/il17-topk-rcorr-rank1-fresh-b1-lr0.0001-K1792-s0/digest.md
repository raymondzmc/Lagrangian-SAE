# Digest: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s0

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s0
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 28 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.79% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.537 against train_kl_window_mean 0.574 over the last 10% of steps (-6.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.571 | - | - | 0.474 [+20.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.526 | - | - | 0.443 [+18.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.526 | - | - | 0.454 [+15.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | - | - | 1754 |
| trained numbers (count) | 235397120 | - | - | 235110400 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1450: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 2450: spike: one training batch at 2.85 nats against a mean of 0.711 before it
- step 2950: spike: one training batch at 3.25 nats against a mean of 0.681 before it
- step 5000: best validation_kl on the probe batch: 0.526 nats
- step 5000: kept set never stops changing (final rate 0.282 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000121)
- step 5000: spike: one training batch at 2.88 nats against a mean of 0.563 before it

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.09 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 3.20 | 4.08 | 1790 | 1.00 | 0.263 | 0.00149 |
| 20 | 2.19 | 2.73 | 1790 | 1.00 | 0.658 | 0.00338 |
| 40 | 1.20 | 1.36 | 1790 | 1.00 | 1.38 | 0.00655 |
| 60 | 0.969 | 1.06 | 1790 | 1.00 | 1.93 | 0.00753 |
| 120 | 0.813 | 0.903 | 1790 | 1.00 | 3.92 | 0.00948 |
| 220 | 0.770 | 0.853 | 1790 | 1.00 | 6.59 | 0.0112 |
| 420 | 0.713 | 0.777 | 1790 | 1.00 | 10.5 | 0.0136 |
| 800 | 0.687 | 0.751 | 1790 | 1.00 | 15.9 | 0.0169 |
| 1450 | 0.859 | 0.784 | 1790 | 1.00 | 24.3 | 0.0239 |
| 2700 | 0.605 | 0.641 | 1790 | 1.00 | 30.3 | 0.0254 |
| 5000 | 0.526 | 0.611 | 1790 | 1.00 | 31.9 | 0.0260 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.497 | 0.297 | 0.206 | 0.0978 | 3.50 | 3.33 |
| 1 | 64.0 | 0.446 | 0.258 | 0.296 | 0.0712 | 5.13 | 3.99 |
| 2 | 64.0 | 0.552 | 0.260 | 0.187 | 0.0906 | 5.46 | 4.25 |
| 3 | 64.0 | 0.521 | 0.215 | 0.265 | 0.0840 | 5.48 | 4.42 |
| 4 | 64.0 | 0.636 | 0.210 | 0.154 | 0.0751 | 5.51 | 4.45 |
| 5 | 64.0 | 0.673 | 0.201 | 0.126 | 0.0662 | 5.32 | 4.42 |
| 6 | 64.0 | 0.704 | 0.189 | 0.107 | 0.0555 | 6.12 | 4.57 |
| 7 | 64.0 | 0.691 | 0.185 | 0.123 | 0.0505 | 5.83 | 4.64 |
| 8 | 64.0 | 0.709 | 0.175 | 0.116 | 0.0414 | 5.86 | 4.69 |
| 9 | 64.0 | 0.688 | 0.148 | 0.164 | 0.0442 | 5.86 | 4.79 |
| 10 | 64.0 | 0.615 | 0.117 | 0.268 | 0.0428 | 5.70 | 4.90 |
| 11 | 64.0 | 0.710 | 0.130 | 0.160 | 0.0328 | 5.65 | 4.99 |
| 12 | 64.0 | 0.725 | 0.132 | 0.143 | 0.0326 | 5.75 | 5.13 |
| 13 | 64.0 | 0.727 | 0.129 | 0.143 | 0.0248 | 5.94 | 5.20 |
| 14 | 64.0 | 0.748 | 0.116 | 0.136 | 0.0254 | 5.89 | 5.19 |
| 15 | 64.0 | 0.716 | 0.105 | 0.179 | 0.0276 | 5.90 | 5.57 |
| 16 | 64.0 | 0.774 | 0.0688 | 0.157 | 0.0441 | 6.30 | 5.81 |
| 17 | 64.0 | 0.746 | 0.0535 | 0.201 | 0.0259 | 6.44 | 5.84 |
| 18 | 64.0 | 0.754 | 0.0456 | 0.201 | 0.0257 | 6.30 | 6.00 |
| 19 | 64.0 | 0.762 | 0.0332 | 0.205 | 0.0343 | 6.40 | 6.16 |
| 20 | 64.0 | 0.705 | 0.0262 | 0.268 | 0.0275 | 6.77 | 6.67 |
| 21 | 64.0 | 0.707 | 0.0209 | 0.272 | 0.0255 | 6.80 | 6.79 |
| 22 | 64.0 | 0.667 | 0.0184 | 0.314 | 0.0214 | 7.05 | 7.07 |
| 23 | 64.0 | 0.664 | 0.0177 | 0.318 | 0.0199 | 7.18 | 7.09 |
| 24 | 64.0 | 0.570 | 0.0133 | 0.416 | 0.0242 | 6.87 | 7.14 |
| 25 | 64.0 | 0.566 | 0.0119 | 0.422 | 0.0321 | 7.01 | 7.25 |
| 26 | 64.0 | 0.420 | 0.0100 | 0.570 | 0.0583 | 6.51 | 7.32 |
| 27 | 64.0 | 0.454 | 0.00406 | 0.542 | 0.109 | 4.79 | 7.02 |

## h. Anomalies

- none flagged
