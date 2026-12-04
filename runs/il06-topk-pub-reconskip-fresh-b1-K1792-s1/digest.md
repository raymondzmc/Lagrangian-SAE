# Digest: il06-topk-pub-reconskip-fresh-b1-K1792-s1

## a. Header

- run: il06-topk-pub-reconskip-fresh-b1-K1792-s1
- parent: il06-topk-pub-reconskip-fresh-b1-K1792-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 1 (data order 1) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was -0.6% against tuned top-k on validation (0.4277 against 0.4304).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.4357) within the one-seed noise line of seed 42's difference
  (-0.6%), i.e. the same reading: level
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.437 against train_kl_window_mean 0.431 over the last 10% of steps (+1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.430 | 0.436 [-1.4%] | - | 0.428 [+0.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.423 | 0.428 [-1.2%] | - | 0.415 [+2.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.423 | 0.428 [-1.2%] | - | 0.415 [+2.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1500: spike: one training batch at 1.36 nats against a mean of 0.532 before it
- step 1800: spike: one training batch at 1.34 nats against a mean of 0.499 before it
- step 3150: output_share_from_bypass at 90% of its final value
- step 3300: spike: one training batch at 1.04 nats against a mean of 0.456 before it
- step 3950: re-mixing matrix at 90% of its final change
- step 4050: bypass matrix at 90% of its final norm
- step 5000: best validation_kl on the probe batch: 0.423 nats
- step 5000: kept set never stops changing (final rate 0.384 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000787)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.63 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.34 | 5.10 | 1790 | 1.00 | 0.0135 | 0.000120 |
| 20 | 4.86 | 4.74 | 1790 | 1.00 | 0.0532 | 0.000452 |
| 40 | 3.66 | 3.67 | 1790 | 1.00 | 0.201 | 0.00167 |
| 60 | 2.81 | 2.81 | 1790 | 1.00 | 0.422 | 0.00363 |
| 120 | 1.27 | 1.36 | 1790 | 1.00 | 1.54 | 0.0123 |
| 220 | 0.747 | 0.774 | 1790 | 1.00 | 4.51 | 0.0338 |
| 420 | 0.620 | 0.663 | 1790 | 1.00 | 8.65 | 0.0679 |
| 800 | 0.550 | 0.564 | 1790 | 1.00 | 13.3 | 0.0958 |
| 1450 | 0.526 | 0.532 | 1790 | 1.00 | 18.6 | 0.116 |
| 2700 | 0.471 | 0.444 | 1790 | 1.00 | 25.2 | 0.137 |
| 5000 | 0.423 | 0.435 | 1790 | 1.00 | 33.2 | 0.157 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.595 | 0.396 | 0.00932 | 0.0882 | 5.87 | 3.39 |
| 1 | 64.0 | 0.571 | 0.420 | 0.00897 | 0.0512 | 5.72 | 3.61 |
| 2 | 64.0 | 0.572 | 0.416 | 0.0115 | 0.0590 | 3.79 | 4.42 |
| 3 | 64.0 | 0.607 | 0.384 | 0.00888 | 0.0408 | 5.43 | 5.45 |
| 4 | 64.0 | 0.632 | 0.360 | 0.00712 | 0.0315 | 5.36 | 6.16 |
| 5 | 64.0 | 0.609 | 0.385 | 0.00678 | 0.0325 | 5.52 | 6.58 |
| 6 | 64.0 | 0.615 | 0.380 | 0.00577 | 0.0261 | 5.47 | 7.20 |
| 7 | 64.0 | 0.625 | 0.369 | 0.00549 | 0.0198 | 5.58 | 7.16 |
| 8 | 64.0 | 0.615 | 0.379 | 0.00555 | 0.0173 | 5.50 | 7.28 |
| 9 | 64.0 | 0.616 | 0.377 | 0.00726 | 0.0147 | 5.71 | 7.69 |
| 10 | 64.0 | 0.608 | 0.384 | 0.00809 | 0.0154 | 6.10 | 7.44 |
| 11 | 64.0 | 0.619 | 0.375 | 0.00573 | 0.0146 | 6.45 | 8.57 |
| 12 | 64.0 | 0.589 | 0.404 | 0.00704 | 0.0149 | 6.91 | 9.03 |
| 13 | 64.0 | 0.603 | 0.390 | 0.00669 | 0.0125 | 6.89 | 8.62 |
| 14 | 64.0 | 0.619 | 0.374 | 0.00661 | 0.0127 | 6.85 | 8.28 |
| 15 | 64.0 | 0.621 | 0.371 | 0.00795 | 0.0144 | 7.08 | 8.90 |
| 16 | 64.0 | 0.665 | 0.330 | 0.00573 | 0.0239 | 7.03 | 9.54 |
| 17 | 64.0 | 0.751 | 0.243 | 0.00595 | 0.0162 | 6.63 | 8.24 |
| 18 | 64.0 | 0.751 | 0.243 | 0.00604 | 0.0190 | 6.65 | 8.75 |
| 19 | 64.0 | 0.775 | 0.220 | 0.00531 | 0.0296 | 6.93 | 9.38 |
| 20 | 64.0 | 0.798 | 0.197 | 0.00507 | 0.0239 | 6.57 | 8.93 |
| 21 | 64.0 | 0.862 | 0.135 | 0.00330 | 0.0231 | 6.49 | 8.70 |
| 22 | 64.0 | 0.889 | 0.108 | 0.00256 | 0.0189 | 6.24 | 8.31 |
| 23 | 64.0 | 0.896 | 0.102 | 0.00251 | 0.0189 | 6.28 | 8.21 |
| 24 | 64.0 | 0.915 | 0.0830 | 0.00200 | 0.0195 | 6.44 | 8.51 |
| 25 | 64.0 | 0.913 | 0.0852 | 0.00201 | 0.0274 | 6.71 | 9.15 |
| 26 | 64.0 | 0.900 | 0.0978 | 0.00260 | 0.0382 | 7.26 | 10.3 |
| 27 | 64.0 | 0.972 | 0.0277 | 0.000543 | 0.0302 | 6.81 | 8.55 |

## h. Anomalies

- none flagged
