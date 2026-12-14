# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 6c4c22e2d6
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- test KL within 2% of top-k + trained correction at this count and seed (0.5455 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.4557)

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.94% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.531 against train_kl_window_mean 0.543 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.544 | 0.548 [-0.7%] | - | 0.459 [+18.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.523 | 0.529 [-1.2%] | - | 0.447 [+17.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.523 | 0.529 [-1.2%] | - | 0.447 [+17.2%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 894.5 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 1.70 nats against a mean of 0.827 before it
- step 850: spike: one training batch at 1.66 nats against a mean of 0.813 before it
- step 2300: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 4950: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.523 nats
- step 5000: kept set never stops changing (final rate 0.242 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.95 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.13 | 3.28 | 896 | 1.00 | 0.163 | 0.00403 |
| 20 | 2.36 | 2.60 | 896 | 1.00 | 0.428 | 0.00991 |
| 40 | 1.47 | 1.62 | 896 | 1.00 | 0.925 | 0.0189 |
| 60 | 1.23 | 1.25 | 896 | 1.00 | 1.32 | 0.0222 |
| 120 | 1.02 | 1.01 | 896 | 1.00 | 2.61 | 0.0285 |
| 220 | 0.915 | 0.902 | 896 | 1.00 | 4.29 | 0.0352 |
| 420 | 0.828 | 0.816 | 896 | 1.00 | 6.64 | 0.0427 |
| 800 | 0.765 | 0.813 | 896 | 1.00 | 10.2 | 0.0543 |
| 1450 | 0.702 | 0.706 | 896 | 1.00 | 13.9 | 0.0636 |
| 2700 | 0.609 | 0.628 | 896 | 1.00 | 17.9 | 0.0744 |
| 5000 | 0.523 | 0.546 | 896 | 1.00 | 19.4 | 0.0803 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.438 | 0.360 | 0.202 | 0.119 | 2.53 | 2.13 |
| 1 | 32.0 | 0.420 | 0.305 | 0.275 | 0.0741 | 2.69 | 2.08 |
| 2 | 32.0 | 0.435 | 0.319 | 0.246 | 0.0864 | 2.95 | 2.38 |
| 3 | 32.0 | 0.518 | 0.268 | 0.214 | 0.0824 | 3.23 | 2.53 |
| 4 | 32.0 | 0.587 | 0.261 | 0.152 | 0.0725 | 3.31 | 2.54 |
| 5 | 32.0 | 0.575 | 0.268 | 0.157 | 0.0652 | 3.31 | 2.48 |
| 6 | 32.0 | 0.630 | 0.259 | 0.111 | 0.0630 | 3.50 | 2.55 |
| 7 | 32.0 | 0.618 | 0.246 | 0.136 | 0.0453 | 3.43 | 2.58 |
| 8 | 32.0 | 0.616 | 0.246 | 0.138 | 0.0396 | 3.44 | 2.58 |
| 9 | 32.0 | 0.594 | 0.231 | 0.174 | 0.0382 | 3.26 | 2.64 |
| 10 | 32.0 | 0.534 | 0.216 | 0.250 | 0.0378 | 3.17 | 2.74 |
| 11 | 32.0 | 0.576 | 0.238 | 0.186 | 0.0345 | 3.20 | 2.79 |
| 12 | 32.0 | 0.575 | 0.233 | 0.191 | 0.0300 | 3.24 | 2.85 |
| 13 | 32.0 | 0.582 | 0.233 | 0.185 | 0.0269 | 3.31 | 2.94 |
| 14 | 32.0 | 0.590 | 0.225 | 0.185 | 0.0286 | 3.34 | 3.02 |
| 15 | 32.0 | 0.555 | 0.206 | 0.239 | 0.0358 | 3.35 | 3.20 |
| 16 | 32.0 | 0.622 | 0.168 | 0.211 | 0.0549 | 3.49 | 3.40 |
| 17 | 32.0 | 0.659 | 0.125 | 0.216 | 0.0361 | 3.89 | 3.53 |
| 18 | 32.0 | 0.642 | 0.125 | 0.233 | 0.0403 | 3.91 | 3.82 |
| 19 | 32.0 | 0.631 | 0.103 | 0.265 | 0.0572 | 3.83 | 4.10 |
| 20 | 32.0 | 0.594 | 0.0903 | 0.315 | 0.0483 | 4.19 | 4.35 |
| 21 | 32.0 | 0.582 | 0.0689 | 0.349 | 0.0455 | 4.30 | 4.61 |
| 22 | 32.0 | 0.546 | 0.0615 | 0.393 | 0.0383 | 4.52 | 4.74 |
| 23 | 32.0 | 0.570 | 0.0599 | 0.370 | 0.0396 | 4.72 | 4.86 |
| 24 | 32.0 | 0.516 | 0.0469 | 0.437 | 0.0361 | 4.67 | 5.02 |
| 25 | 32.0 | 0.510 | 0.0496 | 0.440 | 0.0455 | 4.73 | 5.29 |
| 26 | 32.0 | 0.511 | 0.0446 | 0.444 | 0.0698 | 4.53 | 5.55 |
| 27 | 32.0 | 0.393 | 0.0171 | 0.590 | 0.0838 | 3.14 | 5.37 |

## h. Anomalies

- none flagged
