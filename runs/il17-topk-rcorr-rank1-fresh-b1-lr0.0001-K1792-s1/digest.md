# Digest: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s1

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s1
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.23% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.533 against train_kl_window_mean 0.577 over the last 10% of steps (-7.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.566 | 0.569 [-0.6%] | - | 0.462 [+22.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.523 | 0.551 [-5.1%] | - | 0.449 [+16.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.523 | 0.551 [-5.1%] | - | 0.456 [+14.7%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1738 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2000: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2750: spike: one training batch at 2.64 nats against a mean of 0.675 before it
- step 2800: spike: one training batch at 3.73 nats against a mean of 0.713 before it
- step 3900: spike: one training batch at 2.48 nats against a mean of 0.600 before it
- step 4800: best validation_kl on the probe batch: 0.521 nats
- step 5000: kept set never stops changing (final rate 0.281 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000124)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.93 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 3.22 | 3.98 | 1790 | 1.00 | 0.248 | 0.00142 |
| 20 | 2.24 | 2.81 | 1790 | 1.00 | 0.629 | 0.00330 |
| 40 | 1.31 | 1.47 | 1790 | 1.00 | 1.33 | 0.00674 |
| 60 | 1.02 | 1.19 | 1790 | 1.00 | 1.89 | 0.00791 |
| 120 | 0.836 | 0.876 | 1790 | 1.00 | 3.85 | 0.00946 |
| 220 | 0.749 | 0.833 | 1790 | 1.00 | 6.45 | 0.0113 |
| 420 | 0.682 | 0.741 | 1790 | 1.00 | 10.3 | 0.0133 |
| 800 | 0.690 | 0.741 | 1790 | 1.00 | 15.7 | 0.0166 |
| 1450 | 0.639 | 0.703 | 1790 | 1.00 | 21.9 | 0.0199 |
| 2700 | 0.617 | 0.675 | 1790 | 1.00 | 29.1 | 0.0247 |
| 5000 | 0.523 | 0.572 | 1790 | 1.00 | 30.9 | 0.0255 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.525 | 0.255 | 0.220 | 0.0763 | 2.25 | 2.28 |
| 1 | 64.0 | 0.455 | 0.243 | 0.302 | 0.0629 | 4.27 | 3.57 |
| 2 | 64.0 | 0.542 | 0.285 | 0.173 | 0.0863 | 5.30 | 4.53 |
| 3 | 64.0 | 0.520 | 0.216 | 0.264 | 0.0751 | 5.50 | 4.40 |
| 4 | 64.0 | 0.640 | 0.206 | 0.154 | 0.0723 | 5.68 | 4.30 |
| 5 | 64.0 | 0.680 | 0.196 | 0.124 | 0.0625 | 5.30 | 4.23 |
| 6 | 64.0 | 0.705 | 0.185 | 0.110 | 0.0558 | 5.66 | 4.26 |
| 7 | 64.0 | 0.700 | 0.178 | 0.122 | 0.0481 | 5.46 | 4.30 |
| 8 | 64.0 | 0.711 | 0.169 | 0.120 | 0.0411 | 5.69 | 4.30 |
| 9 | 64.0 | 0.688 | 0.144 | 0.168 | 0.0439 | 5.43 | 4.40 |
| 10 | 64.0 | 0.619 | 0.116 | 0.265 | 0.0405 | 5.40 | 4.56 |
| 11 | 64.0 | 0.715 | 0.128 | 0.158 | 0.0320 | 5.49 | 4.68 |
| 12 | 64.0 | 0.732 | 0.129 | 0.139 | 0.0319 | 5.58 | 4.77 |
| 13 | 64.0 | 0.733 | 0.127 | 0.140 | 0.0252 | 5.74 | 4.87 |
| 14 | 64.0 | 0.752 | 0.114 | 0.133 | 0.0236 | 5.81 | 4.98 |
| 15 | 64.0 | 0.718 | 0.103 | 0.179 | 0.0264 | 5.77 | 5.27 |
| 16 | 64.0 | 0.780 | 0.0670 | 0.153 | 0.0420 | 5.95 | 5.47 |
| 17 | 64.0 | 0.751 | 0.0518 | 0.197 | 0.0247 | 6.05 | 5.48 |
| 18 | 64.0 | 0.756 | 0.0445 | 0.200 | 0.0251 | 6.09 | 5.62 |
| 19 | 64.0 | 0.762 | 0.0317 | 0.206 | 0.0328 | 6.18 | 5.74 |
| 20 | 64.0 | 0.704 | 0.0261 | 0.270 | 0.0270 | 6.66 | 6.51 |
| 21 | 64.0 | 0.704 | 0.0208 | 0.275 | 0.0258 | 6.84 | 6.70 |
| 22 | 64.0 | 0.662 | 0.0184 | 0.319 | 0.0232 | 6.98 | 7.01 |
| 23 | 64.0 | 0.665 | 0.0176 | 0.317 | 0.0203 | 7.16 | 7.07 |
| 24 | 64.0 | 0.573 | 0.0132 | 0.414 | 0.0246 | 6.91 | 7.19 |
| 25 | 64.0 | 0.569 | 0.0120 | 0.419 | 0.0312 | 7.04 | 7.33 |
| 26 | 64.0 | 0.421 | 0.0101 | 0.568 | 0.0556 | 6.48 | 7.40 |
| 27 | 64.0 | 0.443 | 0.00402 | 0.553 | 0.122 | 4.80 | 7.20 |

## h. Anomalies

- none flagged
