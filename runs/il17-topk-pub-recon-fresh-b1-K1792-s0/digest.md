# Digest: il17-topk-pub-recon-fresh-b1-K1792-s0

## a. Header

- run: il17-topk-pub-recon-fresh-b1-K1792-s0
- parent: il17-topk-pub-recon-fresh-b1-K1792-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: seed 0 (data order 0) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was +7.8% against tuned top-k on validation (0.5910 against 0.5480).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.5739) within the one-seed noise line of seed 42's difference
  (+7.8%), i.e. the same reading: worse
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.32% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.559 against train_kl_window_mean 0.588 over the last 10% of steps (-4.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.590 | 0.574 [+2.8%] | - | 0.591 [-0.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.550 | 0.551 [-0.3%] | - | 0.567 [-3.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.550 | 0.551 [-0.3%] | - | 0.567 [-3.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 117497856 | 234938368 | - | 117497856 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3950: re-mixing matrix at 90% of its final change
- step 4350: spike: one training batch at 1.24 nats against a mean of 0.585 before it
- step 5000: best validation_kl on the probe batch: 0.550 nats
- step 5000: kept set never stops changing (final rate 0.318 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000752)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.47 | 5.72 | 1790 | 1.00 | 0.0263 | 0 |
| 20 | 5.27 | 5.42 | 1790 | 1.00 | 0.108 | 0 |
| 40 | 4.87 | 4.95 | 1790 | 1.00 | 0.411 | 0 |
| 60 | 4.45 | 4.58 | 1790 | 1.00 | 0.900 | 0 |
| 120 | 2.85 | 3.14 | 1790 | 1.00 | 2.90 | 0 |
| 220 | 1.32 | 1.53 | 1790 | 1.00 | 8.19 | 0 |
| 420 | 0.866 | 0.941 | 1790 | 1.00 | 16.8 | 0 |
| 800 | 0.712 | 0.782 | 1790 | 1.00 | 26.3 | 0 |
| 1450 | 0.616 | 0.703 | 1790 | 1.00 | 36.9 | 0 |
| 2700 | 0.573 | 0.610 | 1790 | 1.00 | 50.7 | 0 |
| 5000 | 0.550 | 0.588 | 1790 | 1.00 | 67.1 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.942 | 0 | 0.0580 | 0.0616 | 13.1 |
| 1 | 64.0 | 0.918 | 0 | 0.0818 | 0.0476 | 13.3 |
| 2 | 64.0 | 0.932 | 0 | 0.0680 | 0.0770 | 7.55 |
| 3 | 64.0 | 0.939 | 0 | 0.0610 | 0.0621 | 13.2 |
| 4 | 64.0 | 0.954 | 0 | 0.0463 | 0.0708 | 13.0 |
| 5 | 64.0 | 0.961 | 0 | 0.0389 | 0.0595 | 13.2 |
| 6 | 64.0 | 0.968 | 0 | 0.0316 | 0.0526 | 13.2 |
| 7 | 64.0 | 0.968 | 0 | 0.0320 | 0.0444 | 13.3 |
| 8 | 64.0 | 0.971 | 0 | 0.0287 | 0.0348 | 13.3 |
| 9 | 64.0 | 0.973 | 0 | 0.0269 | 0.0340 | 13.3 |
| 10 | 64.0 | 0.967 | 0 | 0.0332 | 0.0326 | 13.4 |
| 11 | 64.0 | 0.978 | 0 | 0.0219 | 0.0287 | 13.3 |
| 12 | 64.0 | 0.975 | 0 | 0.0254 | 0.0289 | 13.3 |
| 13 | 64.0 | 0.978 | 0 | 0.0221 | 0.0209 | 13.3 |
| 14 | 64.0 | 0.979 | 0 | 0.0207 | 0.0215 | 13.2 |
| 15 | 64.0 | 0.982 | 0 | 0.0180 | 0.0225 | 13.3 |
| 16 | 64.0 | 0.992 | 0 | 0.00786 | 0.0399 | 13.2 |
| 17 | 64.0 | 0.993 | 0 | 0.00665 | 0.0213 | 12.8 |
| 18 | 64.0 | 0.993 | 0 | 0.00690 | 0.0223 | 12.7 |
| 19 | 64.0 | 0.997 | 0 | 0.00291 | 0.0307 | 12.6 |
| 20 | 64.0 | 0.998 | 0 | 0.00183 | 0.0253 | 12.2 |
| 21 | 64.0 | 0.999 | 0 | 0.00133 | 0.0243 | 12.2 |
| 22 | 64.0 | 0.999 | 0 | 0.00103 | 0.0233 | 12.0 |
| 23 | 64.0 | 0.999 | 0 | 0.00102 | 0.0186 | 11.9 |
| 24 | 64.0 | 0.999 | 0 | 0.000763 | 0.0218 | 12.1 |
| 25 | 64.0 | 0.999 | 0 | 0.00102 | 0.0324 | 12.4 |
| 26 | 64.0 | 0.999 | 0 | 0.000520 | 0.0426 | 12.5 |
| 27 | 64.0 | 1.000 | 0 | 0.000111 | 0.0481 | 10.9 |

## h. Anomalies

- none flagged
