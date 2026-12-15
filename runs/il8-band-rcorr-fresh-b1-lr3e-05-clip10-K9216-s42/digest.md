# Digest: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42

## a. Header

- run: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 30779 against K 9216, +234.0%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.86% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.404 against train_kl_window_mean 0.440 over the last 10% of steps (-8.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.653 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.820 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.398 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 30779 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1300: output_share_from_bypass at 90% of its final value
- step 1750: spike: one training batch at 2.19 nats against a mean of 0.645 before it
- step 1850: spike: one training batch at 2.84 nats against a mean of 0.604 before it
- step 1950: bypass matrix at 90% of its final norm
- step 2000: re-mixing matrix at 90% of its final change
- step 2100: spike: one training batch at 2.36 nats against a mean of 0.578 before it
- step 5000: best validation_kl on the probe batch: 0.398 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.286 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.76 | - | 10900 | 0.162 | 0 | 0 |
| 10 | 5.74 | 5.83 | 13800 | 0.187 | 0.175 | 0.00597 |
| 20 | 2.81 | 4.35 | 17200 | 0.241 | 0.493 | 0.0113 |
| 40 | 0.801 | 1.09 | 18300 | 0.283 | 1.34 | 0.0162 |
| 60 | 0.702 | 0.770 | 17900 | 0.285 | 2.40 | 0.0200 |
| 120 | 0.633 | 0.708 | 20900 | 0.277 | 6.04 | 0.0295 |
| 220 | 0.584 | 0.712 | 24200 | 0.255 | 9.69 | 0.0358 |
| 420 | 0.580 | 0.679 | 24800 | 0.255 | 13.7 | 0.0425 |
| 800 | 0.575 | 0.644 | 27900 | 0.237 | 18.5 | 0.0476 |
| 1450 | 0.580 | 0.606 | 31400 | 0.216 | 23.5 | 0.0546 |
| 2700 | 0.495 | 0.539 | 31500 | 0.212 | 27.9 | 0.0590 |
| 5000 | 0.398 | 0.436 | 30800 | 0.206 | 28.9 | 0.0594 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 237 | 0.307 | 0.439 | 0.254 | 0.0884 | 4.72 | 4.56 |
| 1 | 2780 | 0.354 | 0.423 | 0.223 | 0.0445 | 4.73 | 3.92 |
| 2 | 4480 | 0.472 | 0.370 | 0.158 | 0.130 | 4.59 | 3.82 |
| 3 | 2350 | 0.541 | 0.314 | 0.145 | 0.0344 | 4.75 | 3.87 |
| 4 | 1370 | 0.466 | 0.254 | 0.280 | 0.0282 | 4.88 | 3.99 |
| 5 | 512 | 0.528 | 0.213 | 0.258 | 0.0247 | 4.88 | 4.10 |
| 6 | 436 | 0.729 | 0.133 | 0.138 | 0.0358 | 4.82 | 4.16 |
| 7 | 463 | 0.634 | 0.230 | 0.137 | 0.0211 | 4.86 | 4.20 |
| 8 | 443 | 0.677 | 0.211 | 0.112 | 0.0267 | 4.81 | 4.22 |
| 9 | 455 | 0.662 | 0.210 | 0.128 | 0.0251 | 4.77 | 4.23 |
| 10 | 530 | 0.652 | 0.209 | 0.139 | 0.0271 | 4.80 | 4.21 |
| 11 | 596 | 0.649 | 0.207 | 0.144 | 0.0259 | 4.80 | 4.20 |
| 12 | 674 | 0.653 | 0.198 | 0.149 | 0.0276 | 4.83 | 4.21 |
| 13 | 745 | 0.678 | 0.200 | 0.122 | 0.0241 | 4.89 | 4.19 |
| 14 | 811 | 0.683 | 0.201 | 0.116 | 0.0262 | 4.90 | 4.20 |
| 15 | 911 | 0.711 | 0.195 | 0.0936 | 0.0233 | 4.95 | 4.19 |
| 16 | 932 | 0.662 | 0.177 | 0.161 | 0.0201 | 4.93 | 4.22 |
| 17 | 959 | 0.697 | 0.184 | 0.119 | 0.0201 | 4.90 | 4.24 |
| 18 | 948 | 0.723 | 0.182 | 0.0941 | 0.0218 | 4.79 | 4.26 |
| 19 | 918 | 0.690 | 0.149 | 0.161 | 0.0156 | 4.75 | 4.28 |
| 20 | 892 | 0.732 | 0.155 | 0.113 | 0.0156 | 4.85 | 4.32 |
| 21 | 846 | 0.778 | 0.147 | 0.0749 | 0.0160 | 4.83 | 4.37 |
| 22 | 811 | 0.762 | 0.118 | 0.121 | 0.0183 | 4.79 | 4.45 |
| 23 | 709 | 0.735 | 0.0934 | 0.172 | 0.0208 | 4.80 | 4.52 |
| 24 | 666 | 0.704 | 0.0732 | 0.222 | 0.0163 | 4.82 | 4.55 |
| 25 | 633 | 0.756 | 0.0691 | 0.175 | 0.0150 | 4.87 | 4.57 |
| 26 | 588 | 0.734 | 0.0615 | 0.205 | 0.0127 | 4.90 | 4.60 |
| 27 | 565 | 0.745 | 0.0555 | 0.199 | 0.0132 | 4.93 | 4.62 |
| 28 | 538 | 0.729 | 0.0454 | 0.226 | 0.0129 | 4.93 | 4.66 |
| 29 | 487 | 0.683 | 0.0401 | 0.276 | 0.0116 | 4.92 | 4.67 |
| 30 | 463 | 0.642 | 0.0349 | 0.323 | 0.0108 | 4.95 | 4.69 |
| 31 | 433 | 0.650 | 0.0313 | 0.319 | 0.0118 | 4.95 | 4.71 |
| 32 | 399 | 0.687 | 0.0305 | 0.282 | 0.0120 | 4.97 | 4.79 |
| 33 | 386 | 0.621 | 0.0251 | 0.354 | 0.0148 | 4.85 | 4.84 |
| 34 | 397 | 0.359 | 0.0153 | 0.626 | 0.0349 | 4.69 | 4.90 |
| 35 | 410 | 0.325 | 0.0114 | 0.664 | 0.0768 | 3.70 | 4.76 |

## h. Anomalies

- layers keeping over three times the uniform count (256): [1, 2, 3, 4, 14, 15, 16, 17, 18, 19, 20, 21, 22]
- layer 2 alone costs 0.130 nats, 5.94 times the median layer
- the mask needs a scale of 1.83 on its selection numbers to keep exactly K
- the probe took 1070 of 3630 seconds, over the 10% allowed
