# Digest: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s1

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s1
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s1
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.68% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.379 against train_kl_window_mean 0.407 over the last 10% of steps (-6.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.401 | 0.403 [-0.4%] | - | 0.352 [+14.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.382 | 0.386 [-1.1%] | - | 0.336 [+13.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.382 | 0.386 [-1.1%] | - | 0.333 [+14.6%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3490 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2000: spike: one training batch at 0.935 nats against a mean of 0.451 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: spike: one training batch at 0.822 nats against a mean of 0.401 before it
- step 4950: best validation_kl on the probe batch: 0.373 nats
- step 5000: kept set never stops changing (final rate 0.241 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.33 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.80 | 2.51 | 3580 | 1.00 | 0.0878 | 0.000544 |
| 20 | 1.72 | 1.78 | 3580 | 1.00 | 0.253 | 0.00142 |
| 40 | 0.996 | 1.14 | 3580 | 1.00 | 0.553 | 0.00276 |
| 60 | 0.818 | 0.889 | 3580 | 1.00 | 0.799 | 0.00382 |
| 120 | 0.631 | 0.675 | 3580 | 1.00 | 1.44 | 0.00529 |
| 220 | 0.578 | 0.608 | 3580 | 1.00 | 2.29 | 0.00661 |
| 420 | 0.516 | 0.528 | 3580 | 1.00 | 3.54 | 0.00785 |
| 800 | 0.490 | 0.502 | 3580 | 1.00 | 5.36 | 0.00933 |
| 1450 | 0.474 | 0.476 | 3580 | 1.00 | 7.58 | 0.0109 |
| 2700 | 0.422 | 0.437 | 3580 | 1.00 | 9.82 | 0.0125 |
| 5000 | 0.382 | 0.408 | 3580 | 1.00 | 10.5 | 0.0131 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.615 | 0.136 | 0.249 | 0.0469 | 0.911 | 0.861 |
| 1 | 128 | 0.477 | 0.137 | 0.386 | 0.0409 | 1.57 | 1.45 |
| 2 | 128 | 0.615 | 0.145 | 0.240 | 0.0553 | 1.80 | 1.52 |
| 3 | 128 | 0.536 | 0.112 | 0.352 | 0.0507 | 1.80 | 1.57 |
| 4 | 128 | 0.657 | 0.126 | 0.217 | 0.0504 | 1.88 | 1.56 |
| 5 | 128 | 0.716 | 0.120 | 0.163 | 0.0469 | 1.81 | 1.56 |
| 6 | 128 | 0.746 | 0.117 | 0.137 | 0.0460 | 1.91 | 1.60 |
| 7 | 128 | 0.735 | 0.114 | 0.151 | 0.0402 | 1.84 | 1.62 |
| 8 | 128 | 0.752 | 0.108 | 0.140 | 0.0321 | 1.90 | 1.63 |
| 9 | 128 | 0.715 | 0.0914 | 0.194 | 0.0305 | 1.85 | 1.67 |
| 10 | 128 | 0.626 | 0.0720 | 0.302 | 0.0295 | 1.86 | 1.71 |
| 11 | 128 | 0.744 | 0.0784 | 0.178 | 0.0240 | 1.85 | 1.73 |
| 12 | 128 | 0.765 | 0.0809 | 0.154 | 0.0235 | 1.90 | 1.75 |
| 13 | 128 | 0.766 | 0.0795 | 0.155 | 0.0176 | 1.93 | 1.78 |
| 14 | 128 | 0.787 | 0.0712 | 0.142 | 0.0165 | 1.97 | 1.82 |
| 15 | 128 | 0.746 | 0.0657 | 0.188 | 0.0180 | 1.99 | 1.92 |
| 16 | 128 | 0.810 | 0.0405 | 0.149 | 0.0269 | 2.11 | 1.99 |
| 17 | 128 | 0.751 | 0.0299 | 0.219 | 0.0147 | 2.21 | 1.98 |
| 18 | 128 | 0.757 | 0.0259 | 0.217 | 0.0151 | 2.21 | 2.07 |
| 19 | 128 | 0.763 | 0.0174 | 0.219 | 0.0186 | 2.22 | 2.09 |
| 20 | 128 | 0.705 | 0.0128 | 0.282 | 0.0135 | 2.29 | 2.18 |
| 21 | 128 | 0.702 | 0.00979 | 0.288 | 0.0107 | 2.33 | 2.21 |
| 22 | 128 | 0.661 | 0.00782 | 0.331 | 0.00975 | 2.32 | 2.25 |
| 23 | 128 | 0.673 | 0.00721 | 0.320 | 0.00905 | 2.39 | 2.24 |
| 24 | 128 | 0.589 | 0.00534 | 0.406 | 0.0113 | 2.33 | 2.26 |
| 25 | 128 | 0.599 | 0.00454 | 0.396 | 0.0179 | 2.30 | 2.30 |
| 26 | 128 | 0.479 | 0.00353 | 0.517 | 0.0251 | 2.14 | 2.32 |
| 27 | 128 | 0.407 | 0.00104 | 0.592 | 0.0271 | 1.50 | 2.19 |

## h. Anomalies

- none flagged
