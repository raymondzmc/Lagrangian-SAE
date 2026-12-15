# Digest: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - optim.clip: (absent) -> torch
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
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.05% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.384 against train_kl_window_mean 0.411 over the last 10% of steps (-6.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.407 | 0.405 [+0.6%] | - | 0.349 [+16.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.386 | 0.380 [+1.5%] | - | 0.314 [+23.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.386 | 0.380 [+1.5%] | - | 0.311 [+23.9%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3537 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2150: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.380 nats
- step 5000: kept set never stops changing (final rate 0.240 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.40 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.94 | 2.60 | 3580 | 1.00 | 0.0835 | 0.000479 |
| 20 | 1.63 | 2.06 | 3580 | 1.00 | 0.238 | 0.00134 |
| 40 | 1.12 | 1.42 | 3580 | 1.00 | 0.532 | 0.00268 |
| 60 | 0.886 | 1.21 | 3580 | 1.00 | 0.788 | 0.00375 |
| 120 | 0.678 | 0.715 | 3580 | 1.00 | 1.46 | 0.00548 |
| 220 | 0.592 | 0.741 | 3580 | 1.00 | 2.24 | 0.00649 |
| 420 | 0.548 | 0.584 | 3580 | 1.00 | 3.41 | 0.00787 |
| 800 | 0.492 | 0.522 | 3580 | 1.00 | 5.02 | 0.00915 |
| 1450 | 0.464 | 0.485 | 3580 | 1.00 | 7.03 | 0.0106 |
| 2700 | 0.426 | 0.444 | 3580 | 1.00 | 9.14 | 0.0120 |
| 5000 | 0.386 | 0.407 | 3580 | 1.00 | 9.86 | 0.0127 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.632 | 0.115 | 0.253 | 0.0436 | 0.653 | 0.657 |
| 1 | 128 | 0.479 | 0.128 | 0.392 | 0.0393 | 1.21 | 1.13 |
| 2 | 128 | 0.619 | 0.132 | 0.249 | 0.0492 | 1.50 | 1.22 |
| 3 | 128 | 0.538 | 0.102 | 0.359 | 0.0522 | 1.47 | 1.30 |
| 4 | 128 | 0.661 | 0.116 | 0.223 | 0.0498 | 1.63 | 1.30 |
| 5 | 128 | 0.723 | 0.109 | 0.168 | 0.0505 | 1.51 | 1.30 |
| 6 | 128 | 0.754 | 0.106 | 0.140 | 0.0461 | 1.71 | 1.37 |
| 7 | 128 | 0.737 | 0.106 | 0.156 | 0.0400 | 1.65 | 1.40 |
| 8 | 128 | 0.758 | 0.0985 | 0.143 | 0.0332 | 1.73 | 1.41 |
| 9 | 128 | 0.715 | 0.0873 | 0.197 | 0.0303 | 1.65 | 1.46 |
| 10 | 128 | 0.626 | 0.0659 | 0.309 | 0.0303 | 1.69 | 1.49 |
| 11 | 128 | 0.744 | 0.0736 | 0.182 | 0.0244 | 1.62 | 1.49 |
| 12 | 128 | 0.764 | 0.0768 | 0.160 | 0.0234 | 1.66 | 1.54 |
| 13 | 128 | 0.766 | 0.0740 | 0.160 | 0.0172 | 1.69 | 1.56 |
| 14 | 128 | 0.787 | 0.0671 | 0.146 | 0.0162 | 1.68 | 1.59 |
| 15 | 128 | 0.743 | 0.0643 | 0.192 | 0.0180 | 1.77 | 1.73 |
| 16 | 128 | 0.810 | 0.0387 | 0.152 | 0.0265 | 1.98 | 1.80 |
| 17 | 128 | 0.748 | 0.0293 | 0.223 | 0.0146 | 2.05 | 1.80 |
| 18 | 128 | 0.755 | 0.0247 | 0.220 | 0.0147 | 2.01 | 1.86 |
| 19 | 128 | 0.762 | 0.0167 | 0.221 | 0.0185 | 2.04 | 1.90 |
| 20 | 128 | 0.700 | 0.0131 | 0.287 | 0.0133 | 2.26 | 2.17 |
| 21 | 128 | 0.701 | 0.0103 | 0.289 | 0.0111 | 2.33 | 2.23 |
| 22 | 128 | 0.662 | 0.00857 | 0.329 | 0.00940 | 2.38 | 2.35 |
| 23 | 128 | 0.670 | 0.00779 | 0.323 | 0.00865 | 2.45 | 2.33 |
| 24 | 128 | 0.589 | 0.00572 | 0.406 | 0.0117 | 2.36 | 2.35 |
| 25 | 128 | 0.594 | 0.00481 | 0.401 | 0.0184 | 2.41 | 2.41 |
| 26 | 128 | 0.476 | 0.00371 | 0.520 | 0.0255 | 2.26 | 2.43 |
| 27 | 128 | 0.400 | 0.00111 | 0.598 | 0.0257 | 1.58 | 2.28 |

## h. Anomalies

- none flagged
