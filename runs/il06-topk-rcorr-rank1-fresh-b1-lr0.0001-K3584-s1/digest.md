# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s1

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s1
- git commit: 6c4c22e2d6
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- test KL within 2% of top-k + trained correction at this count and seed (0.3317 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.2856)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.325 against train_kl_window_mean 0.334 over the last 10% of steps (-2.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.333 | 0.330 [+0.8%] | - | 0.287 [+16.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.323 | 0.320 [+0.8%] | - | 0.273 [+18.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.323 | 0.320 [+0.8%] | - | 0.276 [+17.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3586 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 460: spike: one training batch at 1.71 nats against a mean of 0.536 before it
- step 1400: spike: one training batch at 1.22 nats against a mean of 0.457 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 1.18 nats against a mean of 0.450 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.323 nats
- step 5000: kept set never stops changing (final rate 0.200 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.70 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.14 | 1.33 | 3580 | 1.00 | 0.147 | 0.00299 |
| 20 | 0.867 | 1.03 | 3580 | 1.00 | 0.365 | 0.00681 |
| 40 | 0.679 | 0.710 | 3580 | 1.00 | 0.771 | 0.0124 |
| 60 | 0.611 | 0.633 | 3580 | 1.00 | 1.13 | 0.0149 |
| 120 | 0.564 | 0.574 | 3580 | 1.00 | 2.64 | 0.0215 |
| 220 | 0.506 | 0.535 | 3580 | 1.00 | 4.39 | 0.0268 |
| 420 | 0.509 | 0.554 | 3580 | 1.00 | 7.11 | 0.0349 |
| 800 | 0.504 | 0.483 | 3580 | 1.00 | 10.3 | 0.0437 |
| 1450 | 0.452 | 0.511 | 3580 | 1.00 | 13.5 | 0.0519 |
| 2700 | 0.377 | 0.378 | 3580 | 1.00 | 16.6 | 0.0592 |
| 5000 | 0.323 | 0.338 | 3580 | 1.00 | 17.5 | 0.0618 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.482 | 0.327 | 0.192 | 0.0858 | 2.64 | 2.10 |
| 1 | 128 | 0.457 | 0.289 | 0.255 | 0.0721 | 3.04 | 2.39 |
| 2 | 128 | 0.479 | 0.286 | 0.235 | 0.0714 | 3.23 | 2.56 |
| 3 | 128 | 0.554 | 0.251 | 0.195 | 0.0642 | 3.24 | 2.66 |
| 4 | 128 | 0.607 | 0.252 | 0.141 | 0.0579 | 3.21 | 2.71 |
| 5 | 128 | 0.614 | 0.250 | 0.136 | 0.0547 | 3.23 | 2.67 |
| 6 | 128 | 0.665 | 0.237 | 0.0977 | 0.0457 | 3.35 | 2.73 |
| 7 | 128 | 0.656 | 0.224 | 0.121 | 0.0352 | 3.32 | 2.76 |
| 8 | 128 | 0.661 | 0.220 | 0.119 | 0.0277 | 3.38 | 2.74 |
| 9 | 128 | 0.648 | 0.201 | 0.150 | 0.0264 | 3.23 | 2.76 |
| 10 | 128 | 0.599 | 0.188 | 0.212 | 0.0297 | 3.15 | 2.81 |
| 11 | 128 | 0.663 | 0.189 | 0.148 | 0.0235 | 3.20 | 2.83 |
| 12 | 128 | 0.656 | 0.183 | 0.161 | 0.0215 | 3.24 | 2.84 |
| 13 | 128 | 0.664 | 0.184 | 0.152 | 0.0188 | 3.27 | 2.90 |
| 14 | 128 | 0.674 | 0.173 | 0.153 | 0.0196 | 3.25 | 2.96 |
| 15 | 128 | 0.640 | 0.159 | 0.201 | 0.0241 | 3.25 | 3.06 |
| 16 | 128 | 0.716 | 0.122 | 0.162 | 0.0306 | 3.16 | 3.21 |
| 17 | 128 | 0.716 | 0.104 | 0.180 | 0.0208 | 3.41 | 3.25 |
| 18 | 128 | 0.720 | 0.0966 | 0.183 | 0.0211 | 3.42 | 3.36 |
| 19 | 128 | 0.719 | 0.0753 | 0.206 | 0.0272 | 3.36 | 3.50 |
| 20 | 128 | 0.686 | 0.0626 | 0.251 | 0.0207 | 3.36 | 3.57 |
| 21 | 128 | 0.670 | 0.0456 | 0.284 | 0.0184 | 3.36 | 3.59 |
| 22 | 128 | 0.631 | 0.0396 | 0.330 | 0.0132 | 3.49 | 3.57 |
| 23 | 128 | 0.655 | 0.0377 | 0.308 | 0.0135 | 3.65 | 3.58 |
| 24 | 128 | 0.598 | 0.0299 | 0.372 | 0.0138 | 3.68 | 3.64 |
| 25 | 128 | 0.616 | 0.0316 | 0.352 | 0.0186 | 3.74 | 3.79 |
| 26 | 128 | 0.622 | 0.0283 | 0.350 | 0.0278 | 3.57 | 3.93 |
| 27 | 128 | 0.433 | 0.0119 | 0.555 | 0.0343 | 2.68 | 3.73 |

## h. Anomalies

- none flagged
