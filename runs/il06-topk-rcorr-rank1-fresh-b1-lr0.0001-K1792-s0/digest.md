# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s0

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 6c4c22e2d6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- test KL within 2% of top-k + trained correction at this count and seed (0.4310 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.3632)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.431 against train_kl_window_mean 0.432 over the last 10% of steps (-0.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.431 | 0.434 [-0.5%] | - | 0.375 [+15.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.429 | 0.424 [+1.4%] | - | 0.371 [+15.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.429 | 0.424 [+1.4%] | - | 0.371 [+15.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1775 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1850: spike: one training batch at 1.16 nats against a mean of 0.554 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.427 nats
- step 5000: kept set never stops changing (final rate 0.222 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.94 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.38 | 2.31 | 1790 | 1.00 | 0.159 | 0.00361 |
| 20 | 1.70 | 1.88 | 1790 | 1.00 | 0.401 | 0.00809 |
| 40 | 1.07 | 1.20 | 1790 | 1.00 | 0.854 | 0.0155 |
| 60 | 0.940 | 0.984 | 1790 | 1.00 | 1.22 | 0.0190 |
| 120 | 0.804 | 0.807 | 1790 | 1.00 | 2.42 | 0.0235 |
| 220 | 0.684 | 0.695 | 1790 | 1.00 | 4.00 | 0.0292 |
| 420 | 0.671 | 0.663 | 1790 | 1.00 | 6.61 | 0.0368 |
| 800 | 0.601 | 0.585 | 1790 | 1.00 | 9.44 | 0.0447 |
| 1450 | 0.556 | 0.569 | 1790 | 1.00 | 12.9 | 0.0541 |
| 2700 | 0.516 | 0.519 | 1790 | 1.00 | 16.7 | 0.0641 |
| 5000 | 0.429 | 0.417 | 1790 | 1.00 | 17.9 | 0.0682 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.496 | 0.290 | 0.213 | 0.0825 | 1.93 | 1.60 |
| 1 | 64.0 | 0.450 | 0.264 | 0.286 | 0.0717 | 2.28 | 1.91 |
| 2 | 64.0 | 0.469 | 0.303 | 0.228 | 0.0767 | 2.98 | 2.44 |
| 3 | 64.0 | 0.532 | 0.257 | 0.212 | 0.0686 | 3.16 | 2.62 |
| 4 | 64.0 | 0.595 | 0.254 | 0.151 | 0.0653 | 3.19 | 2.59 |
| 5 | 64.0 | 0.599 | 0.252 | 0.150 | 0.0599 | 3.17 | 2.51 |
| 6 | 64.0 | 0.649 | 0.244 | 0.107 | 0.0537 | 3.30 | 2.57 |
| 7 | 64.0 | 0.642 | 0.228 | 0.130 | 0.0387 | 3.24 | 2.61 |
| 8 | 64.0 | 0.639 | 0.230 | 0.131 | 0.0332 | 3.32 | 2.60 |
| 9 | 64.0 | 0.621 | 0.214 | 0.165 | 0.0316 | 3.09 | 2.67 |
| 10 | 64.0 | 0.571 | 0.198 | 0.231 | 0.0338 | 3.09 | 2.73 |
| 11 | 64.0 | 0.624 | 0.208 | 0.168 | 0.0295 | 3.09 | 2.76 |
| 12 | 64.0 | 0.618 | 0.204 | 0.178 | 0.0261 | 3.13 | 2.81 |
| 13 | 64.0 | 0.628 | 0.204 | 0.167 | 0.0227 | 3.19 | 2.89 |
| 14 | 64.0 | 0.638 | 0.193 | 0.169 | 0.0235 | 3.20 | 2.94 |
| 15 | 64.0 | 0.605 | 0.177 | 0.218 | 0.0281 | 3.22 | 3.09 |
| 16 | 64.0 | 0.676 | 0.140 | 0.184 | 0.0399 | 3.27 | 3.28 |
| 17 | 64.0 | 0.689 | 0.111 | 0.200 | 0.0280 | 3.57 | 3.33 |
| 18 | 64.0 | 0.685 | 0.108 | 0.206 | 0.0309 | 3.58 | 3.55 |
| 19 | 64.0 | 0.677 | 0.0870 | 0.236 | 0.0414 | 3.56 | 3.77 |
| 20 | 64.0 | 0.645 | 0.0741 | 0.281 | 0.0339 | 3.75 | 3.92 |
| 21 | 64.0 | 0.629 | 0.0558 | 0.315 | 0.0303 | 3.81 | 4.08 |
| 22 | 64.0 | 0.592 | 0.0490 | 0.359 | 0.0245 | 3.98 | 4.11 |
| 23 | 64.0 | 0.615 | 0.0469 | 0.338 | 0.0229 | 4.16 | 4.16 |
| 24 | 64.0 | 0.559 | 0.0379 | 0.403 | 0.0243 | 4.15 | 4.27 |
| 25 | 64.0 | 0.570 | 0.0401 | 0.390 | 0.0314 | 4.23 | 4.47 |
| 26 | 64.0 | 0.576 | 0.0360 | 0.388 | 0.0444 | 4.03 | 4.66 |
| 27 | 64.0 | 0.429 | 0.0139 | 0.557 | 0.0526 | 2.92 | 4.46 |

## h. Anomalies

- none flagged
