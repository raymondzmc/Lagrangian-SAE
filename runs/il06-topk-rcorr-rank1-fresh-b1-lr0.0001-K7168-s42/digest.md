# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s42

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.correction: recon_skip -> recon_skip_rank1
  - trainable.loss: (absent) -> kl
  - trainable.slice_gradients: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

M2 of the published baselines. The re-mixing matrix and the bypass already do most of what a term that reads only which neurons are kept can add, so the term changes little.

**Predictions**

- test KL within 2% of top-k + trained correction at this count and seed (0.2539 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.2252)

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.21% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.242 against train_kl_window_mean 0.253 over the last 10% of steps (-4.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.255 | 0.261 [-2.5%] | - | 0.227 [+12.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.238 | 0.247 [-3.4%] | - | 0.216 [+10.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.238 | 0.247 [-3.4%] | - | 0.215 [+11.0%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7138 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 700: spike: one training batch at 1.17 nats against a mean of 0.383 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 2350: spike: one training batch at 1.16 nats against a mean of 0.330 before it
- step 3300: spike: one training batch at 0.804 nats against a mean of 0.305 before it
- step 5000: best validation_kl on the probe batch: 0.238 nats
- step 5000: kept set never stops changing (final rate 0.172 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000101)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.757 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.610 | 0.691 | 7170 | 1.00 | 0.150 | 0.00284 |
| 20 | 0.510 | 0.607 | 7170 | 1.00 | 0.347 | 0.00571 |
| 40 | 0.439 | 0.528 | 7170 | 1.00 | 0.822 | 0.0103 |
| 60 | 0.404 | 0.459 | 7170 | 1.00 | 1.30 | 0.0132 |
| 120 | 0.371 | 0.415 | 7170 | 1.00 | 2.99 | 0.0204 |
| 220 | 0.384 | 0.392 | 7170 | 1.00 | 4.80 | 0.0259 |
| 420 | 0.400 | 0.408 | 7170 | 1.00 | 7.52 | 0.0343 |
| 800 | 0.369 | 0.424 | 7170 | 1.00 | 11.0 | 0.0435 |
| 1450 | 0.365 | 0.379 | 7170 | 1.00 | 14.1 | 0.0503 |
| 2700 | 0.307 | 0.319 | 7170 | 1.00 | 16.7 | 0.0567 |
| 5000 | 0.238 | 0.254 | 7170 | 1.00 | 17.2 | 0.0582 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.475 | 0.350 | 0.174 | 0.0927 | 3.40 | 2.66 |
| 1 | 256 | 0.478 | 0.288 | 0.235 | 0.0758 | 3.19 | 2.52 |
| 2 | 256 | 0.514 | 0.271 | 0.215 | 0.0694 | 3.31 | 2.61 |
| 3 | 256 | 0.568 | 0.246 | 0.186 | 0.0564 | 3.32 | 2.72 |
| 4 | 256 | 0.622 | 0.245 | 0.132 | 0.0540 | 3.29 | 2.79 |
| 5 | 256 | 0.628 | 0.244 | 0.127 | 0.0504 | 3.28 | 2.76 |
| 6 | 256 | 0.673 | 0.234 | 0.0932 | 0.0415 | 3.42 | 2.84 |
| 7 | 256 | 0.665 | 0.220 | 0.115 | 0.0290 | 3.39 | 2.86 |
| 8 | 256 | 0.666 | 0.219 | 0.116 | 0.0253 | 3.45 | 2.86 |
| 9 | 256 | 0.657 | 0.203 | 0.140 | 0.0231 | 3.35 | 2.91 |
| 10 | 256 | 0.618 | 0.184 | 0.198 | 0.0263 | 3.26 | 2.92 |
| 11 | 256 | 0.684 | 0.178 | 0.138 | 0.0183 | 3.26 | 2.91 |
| 12 | 256 | 0.677 | 0.175 | 0.149 | 0.0171 | 3.28 | 2.93 |
| 13 | 256 | 0.683 | 0.178 | 0.140 | 0.0144 | 3.30 | 2.96 |
| 14 | 256 | 0.695 | 0.163 | 0.142 | 0.0158 | 3.27 | 2.99 |
| 15 | 256 | 0.664 | 0.147 | 0.189 | 0.0202 | 3.26 | 3.07 |
| 16 | 256 | 0.741 | 0.110 | 0.149 | 0.0210 | 3.13 | 3.15 |
| 17 | 256 | 0.730 | 0.0995 | 0.170 | 0.0156 | 3.27 | 3.20 |
| 18 | 256 | 0.740 | 0.0887 | 0.171 | 0.0136 | 3.27 | 3.24 |
| 19 | 256 | 0.743 | 0.0671 | 0.190 | 0.0163 | 3.20 | 3.34 |
| 20 | 256 | 0.711 | 0.0551 | 0.234 | 0.0124 | 3.13 | 3.36 |
| 21 | 256 | 0.691 | 0.0381 | 0.271 | 0.0105 | 3.07 | 3.34 |
| 22 | 256 | 0.650 | 0.0339 | 0.316 | 0.00794 | 3.15 | 3.29 |
| 23 | 256 | 0.667 | 0.0321 | 0.301 | 0.00845 | 3.29 | 3.28 |
| 24 | 256 | 0.615 | 0.0252 | 0.360 | 0.00840 | 3.32 | 3.32 |
| 25 | 256 | 0.638 | 0.0268 | 0.335 | 0.00941 | 3.35 | 3.41 |
| 26 | 256 | 0.641 | 0.0263 | 0.333 | 0.0166 | 3.18 | 3.51 |
| 27 | 256 | 0.422 | 0.0115 | 0.567 | 0.0319 | 2.50 | 3.34 |

## h. Anomalies

- none flagged
