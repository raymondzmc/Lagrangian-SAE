# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s0

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- still improving at the end: yes (validation_kl changes by -2.76% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.259 against train_kl_window_mean 0.266 over the last 10% of steps (-2.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.265 | 0.254 [+4.1%] | - | 0.229 [+15.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.255 | 0.246 [+3.9%] | - | 0.224 [+14.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.255 | 0.246 [+3.9%] | - | 0.222 [+14.8%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7104 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1500: output_share_from_bypass at 90% of its final value
- step 1850: re-mixing matrix at 90% of its final change
- step 1850: bypass matrix at 90% of its final norm
- step 1850: spike: one training batch at 1.63 nats against a mean of 0.397 before it
- step 4100: spike: one training batch at 1.44 nats against a mean of 0.276 before it
- step 4200: spike: one training batch at 1.57 nats against a mean of 0.285 before it
- step 4400: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.255 nats
- step 5000: kept set never stops changing (final rate 0.161 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.803 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.621 | 0.723 | 7170 | 1.00 | 0.146 | 0.00277 |
| 20 | 0.521 | 0.583 | 7170 | 1.00 | 0.342 | 0.00571 |
| 40 | 0.411 | 0.448 | 7170 | 1.00 | 0.757 | 0.0101 |
| 60 | 0.389 | 0.410 | 7170 | 1.00 | 1.20 | 0.0126 |
| 120 | 0.400 | 0.423 | 7170 | 1.00 | 2.94 | 0.0194 |
| 220 | 0.390 | 0.399 | 7170 | 1.00 | 4.97 | 0.0264 |
| 420 | 0.399 | 0.432 | 7170 | 1.00 | 7.53 | 0.0335 |
| 800 | 0.400 | 0.384 | 7170 | 1.00 | 10.8 | 0.0425 |
| 1450 | 0.373 | 0.404 | 7170 | 1.00 | 14.5 | 0.0523 |
| 2700 | 0.338 | 0.334 | 7170 | 1.00 | 17.4 | 0.0593 |
| 5000 | 0.255 | 0.256 | 7170 | 1.00 | 17.9 | 0.0599 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.448 | 0.386 | 0.166 | 0.106 | 3.75 | 3.02 |
| 1 | 256 | 0.466 | 0.309 | 0.225 | 0.0718 | 3.48 | 2.80 |
| 2 | 256 | 0.516 | 0.293 | 0.191 | 0.0737 | 3.49 | 2.80 |
| 3 | 256 | 0.569 | 0.249 | 0.181 | 0.0619 | 3.45 | 2.89 |
| 4 | 256 | 0.622 | 0.248 | 0.129 | 0.0581 | 3.38 | 2.97 |
| 5 | 256 | 0.626 | 0.248 | 0.126 | 0.0506 | 3.40 | 2.93 |
| 6 | 256 | 0.669 | 0.239 | 0.0918 | 0.0423 | 3.54 | 3.02 |
| 7 | 256 | 0.657 | 0.230 | 0.113 | 0.0323 | 3.52 | 3.06 |
| 8 | 256 | 0.660 | 0.226 | 0.114 | 0.0278 | 3.58 | 3.05 |
| 9 | 256 | 0.651 | 0.208 | 0.141 | 0.0252 | 3.47 | 3.07 |
| 10 | 256 | 0.616 | 0.190 | 0.194 | 0.0280 | 3.38 | 3.08 |
| 11 | 256 | 0.682 | 0.183 | 0.136 | 0.0193 | 3.40 | 3.08 |
| 12 | 256 | 0.674 | 0.179 | 0.147 | 0.0178 | 3.42 | 3.09 |
| 13 | 256 | 0.683 | 0.182 | 0.136 | 0.0153 | 3.44 | 3.13 |
| 14 | 256 | 0.694 | 0.167 | 0.139 | 0.0169 | 3.42 | 3.18 |
| 15 | 256 | 0.664 | 0.152 | 0.184 | 0.0206 | 3.42 | 3.27 |
| 16 | 256 | 0.743 | 0.112 | 0.145 | 0.0214 | 3.31 | 3.36 |
| 17 | 256 | 0.731 | 0.100 | 0.169 | 0.0160 | 3.42 | 3.43 |
| 18 | 256 | 0.742 | 0.0892 | 0.169 | 0.0144 | 3.45 | 3.43 |
| 19 | 256 | 0.742 | 0.0684 | 0.190 | 0.0171 | 3.29 | 3.51 |
| 20 | 256 | 0.712 | 0.0563 | 0.232 | 0.0127 | 3.21 | 3.52 |
| 21 | 256 | 0.692 | 0.0393 | 0.269 | 0.0107 | 3.14 | 3.48 |
| 22 | 256 | 0.649 | 0.0350 | 0.316 | 0.00828 | 3.22 | 3.42 |
| 23 | 256 | 0.665 | 0.0329 | 0.302 | 0.00918 | 3.33 | 3.41 |
| 24 | 256 | 0.614 | 0.0258 | 0.360 | 0.00888 | 3.36 | 3.44 |
| 25 | 256 | 0.641 | 0.0275 | 0.332 | 0.00985 | 3.41 | 3.52 |
| 26 | 256 | 0.642 | 0.0263 | 0.332 | 0.0170 | 3.23 | 3.59 |
| 27 | 256 | 0.431 | 0.0119 | 0.557 | 0.0383 | 2.57 | 3.41 |

## h. Anomalies

- layer 0 alone costs 0.106 nats, 5.15 times the median layer
