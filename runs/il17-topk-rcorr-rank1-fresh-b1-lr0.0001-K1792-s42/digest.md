# Digest: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.correction: recon_skip -> recon_skip_rank1
  - trainable.loss: (absent) -> kl
  - trainable.slice_gradients: (absent) -> False
  - trainable.student_devices: (absent) -> 1

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.504 against train_kl_window_mean 0.555 over the last 10% of steps (-9.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.550 | 0.548 [+0.4%] | - | 0.473 [+16.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.495 | 0.510 [-3.0%] | - | 0.436 [+13.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.495 | 0.510 [-3.0%] | - | 0.437 [+13.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1762 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2150: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 1.91 nats against a mean of 0.672 before it
- step 2350: spike: one training batch at 1.83 nats against a mean of 0.673 before it
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3200: spike: one training batch at 2.18 nats against a mean of 0.628 before it
- step 4950: best validation_kl on the probe batch: 0.493 nats
- step 5000: kept set never stops changing (final rate 0.281 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000116)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.97 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 4.04 | 4.38 | 1790 | 1.00 | 0.252 | 0.00161 |
| 20 | 3.42 | 3.38 | 1790 | 1.00 | 0.603 | 0.00339 |
| 40 | 2.03 | 1.87 | 1790 | 1.00 | 1.23 | 0.00632 |
| 60 | 1.12 | 1.38 | 1790 | 1.00 | 1.77 | 0.00774 |
| 120 | 0.855 | 0.977 | 1790 | 1.00 | 3.44 | 0.00920 |
| 220 | 0.751 | 0.880 | 1790 | 1.00 | 5.76 | 0.0108 |
| 420 | 0.723 | 0.760 | 1790 | 1.00 | 9.05 | 0.0127 |
| 800 | 0.650 | 0.722 | 1790 | 1.00 | 13.8 | 0.0154 |
| 1450 | 0.643 | 0.688 | 1790 | 1.00 | 19.5 | 0.0184 |
| 2700 | 0.596 | 0.649 | 1790 | 1.00 | 25.8 | 0.0222 |
| 5000 | 0.495 | 0.545 | 1790 | 1.00 | 27.6 | 0.0234 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.592 | 0.163 | 0.244 | 0.0597 | 1.01 | 0.945 |
| 1 | 64.0 | 0.460 | 0.191 | 0.348 | 0.0492 | 2.20 | 2.18 |
| 2 | 64.0 | 0.556 | 0.239 | 0.204 | 0.0648 | 4.17 | 3.26 |
| 3 | 64.0 | 0.514 | 0.194 | 0.292 | 0.0702 | 4.51 | 3.59 |
| 4 | 64.0 | 0.639 | 0.192 | 0.168 | 0.0615 | 4.90 | 3.41 |
| 5 | 64.0 | 0.686 | 0.180 | 0.134 | 0.0580 | 4.50 | 3.30 |
| 6 | 64.0 | 0.717 | 0.169 | 0.114 | 0.0496 | 5.02 | 3.36 |
| 7 | 64.0 | 0.704 | 0.165 | 0.131 | 0.0473 | 4.78 | 3.38 |
| 8 | 64.0 | 0.726 | 0.152 | 0.123 | 0.0410 | 4.82 | 3.42 |
| 9 | 64.0 | 0.694 | 0.134 | 0.171 | 0.0412 | 4.66 | 3.57 |
| 10 | 64.0 | 0.622 | 0.103 | 0.274 | 0.0394 | 4.57 | 3.64 |
| 11 | 64.0 | 0.715 | 0.119 | 0.166 | 0.0321 | 4.50 | 3.76 |
| 12 | 64.0 | 0.730 | 0.123 | 0.147 | 0.0303 | 4.50 | 3.94 |
| 13 | 64.0 | 0.735 | 0.118 | 0.147 | 0.0233 | 4.76 | 4.00 |
| 14 | 64.0 | 0.752 | 0.108 | 0.140 | 0.0224 | 4.81 | 4.12 |
| 15 | 64.0 | 0.720 | 0.0988 | 0.181 | 0.0266 | 4.79 | 4.47 |
| 16 | 64.0 | 0.778 | 0.0636 | 0.159 | 0.0426 | 5.37 | 4.73 |
| 17 | 64.0 | 0.743 | 0.0493 | 0.207 | 0.0246 | 5.61 | 4.74 |
| 18 | 64.0 | 0.750 | 0.0419 | 0.208 | 0.0259 | 5.51 | 4.95 |
| 19 | 64.0 | 0.758 | 0.0301 | 0.212 | 0.0324 | 5.65 | 5.15 |
| 20 | 64.0 | 0.697 | 0.0253 | 0.278 | 0.0269 | 6.38 | 6.07 |
| 21 | 64.0 | 0.698 | 0.0206 | 0.281 | 0.0228 | 6.56 | 6.32 |
| 22 | 64.0 | 0.657 | 0.0182 | 0.325 | 0.0215 | 6.77 | 6.75 |
| 23 | 64.0 | 0.658 | 0.0175 | 0.324 | 0.0194 | 7.02 | 6.77 |
| 24 | 64.0 | 0.569 | 0.0130 | 0.418 | 0.0244 | 6.67 | 6.85 |
| 25 | 64.0 | 0.563 | 0.0117 | 0.426 | 0.0322 | 6.79 | 7.05 |
| 26 | 64.0 | 0.422 | 0.00975 | 0.569 | 0.0545 | 6.21 | 7.13 |
| 27 | 64.0 | 0.439 | 0.00372 | 0.557 | 0.0996 | 4.36 | 6.78 |

## h. Anomalies

- none flagged
