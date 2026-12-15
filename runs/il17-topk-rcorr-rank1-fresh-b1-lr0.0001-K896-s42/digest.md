# Digest: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.659 against train_kl_window_mean 0.712 over the last 10% of steps (-7.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.701 | 0.712 [-1.5%] | - | 0.630 [+11.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.648 | 0.643 [+0.6%] | - | 0.618 [+4.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.648 | 0.643 [+0.6%] | - | 0.620 [+4.5%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 873.0 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1700: spike: one training batch at 3.49 nats against a mean of 0.881 before it
- step 2000: spike: one training batch at 2.46 nats against a mean of 0.871 before it
- step 2150: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 2.55 nats against a mean of 0.864 before it
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 5000: best validation_kl on the probe batch: 0.648 nats
- step 5000: kept set never stops changing (final rate 0.317 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000126)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.40 | - | 896 | 1.00 | 0 | 0 |
| 10 | 5.45 | 5.96 | 896 | 1.00 | 0.254 | 0.00186 |
| 20 | 4.46 | 4.66 | 896 | 1.00 | 0.571 | 0.00316 |
| 40 | 2.64 | 2.87 | 896 | 1.00 | 1.16 | 0.00668 |
| 60 | 1.63 | 2.01 | 896 | 1.00 | 1.78 | 0.00922 |
| 120 | 1.18 | 1.26 | 896 | 1.00 | 3.66 | 0.0117 |
| 220 | 1.06 | 1.14 | 896 | 1.00 | 6.03 | 0.0135 |
| 420 | 0.993 | 1.04 | 896 | 1.00 | 9.75 | 0.0158 |
| 800 | 0.888 | 0.936 | 896 | 1.00 | 14.3 | 0.0187 |
| 1450 | 0.834 | 0.896 | 896 | 1.00 | 20.0 | 0.0218 |
| 2700 | 0.765 | 0.809 | 896 | 1.00 | 26.4 | 0.0260 |
| 5000 | 0.648 | 0.703 | 896 | 1.00 | 28.5 | 0.0276 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.540 | 0.228 | 0.232 | 0.0858 | 2.07 | 1.95 |
| 1 | 32.0 | 0.457 | 0.211 | 0.332 | 0.0581 | 3.13 | 2.55 |
| 2 | 32.0 | 0.567 | 0.232 | 0.201 | 0.0799 | 3.77 | 2.88 |
| 3 | 32.0 | 0.522 | 0.194 | 0.284 | 0.0733 | 4.38 | 3.20 |
| 4 | 32.0 | 0.639 | 0.202 | 0.159 | 0.0759 | 4.79 | 3.17 |
| 5 | 32.0 | 0.679 | 0.187 | 0.133 | 0.0673 | 4.42 | 3.18 |
| 6 | 32.0 | 0.704 | 0.179 | 0.117 | 0.0574 | 4.92 | 3.32 |
| 7 | 32.0 | 0.693 | 0.178 | 0.129 | 0.0529 | 4.97 | 3.48 |
| 8 | 32.0 | 0.707 | 0.168 | 0.125 | 0.0480 | 4.93 | 3.56 |
| 9 | 32.0 | 0.676 | 0.149 | 0.175 | 0.0489 | 4.91 | 3.78 |
| 10 | 32.0 | 0.596 | 0.122 | 0.283 | 0.0486 | 4.95 | 3.93 |
| 11 | 32.0 | 0.687 | 0.137 | 0.176 | 0.0391 | 4.80 | 4.09 |
| 12 | 32.0 | 0.705 | 0.140 | 0.155 | 0.0348 | 4.93 | 4.17 |
| 13 | 32.0 | 0.702 | 0.137 | 0.161 | 0.0291 | 5.10 | 4.28 |
| 14 | 32.0 | 0.723 | 0.126 | 0.152 | 0.0297 | 5.18 | 4.37 |
| 15 | 32.0 | 0.684 | 0.113 | 0.203 | 0.0316 | 5.04 | 4.72 |
| 16 | 32.0 | 0.739 | 0.0768 | 0.184 | 0.0565 | 5.64 | 4.99 |
| 17 | 32.0 | 0.718 | 0.0574 | 0.225 | 0.0336 | 5.95 | 5.05 |
| 18 | 32.0 | 0.714 | 0.0515 | 0.234 | 0.0345 | 5.98 | 5.37 |
| 19 | 32.0 | 0.723 | 0.0385 | 0.239 | 0.0436 | 6.19 | 5.60 |
| 20 | 32.0 | 0.660 | 0.0323 | 0.308 | 0.0373 | 6.79 | 6.55 |
| 21 | 32.0 | 0.661 | 0.0261 | 0.313 | 0.0366 | 6.90 | 6.81 |
| 22 | 32.0 | 0.617 | 0.0226 | 0.361 | 0.0328 | 7.02 | 7.16 |
| 23 | 32.0 | 0.616 | 0.0219 | 0.362 | 0.0290 | 7.22 | 7.15 |
| 24 | 32.0 | 0.525 | 0.0161 | 0.458 | 0.0374 | 6.68 | 7.29 |
| 25 | 32.0 | 0.516 | 0.0143 | 0.470 | 0.0486 | 6.75 | 7.53 |
| 26 | 32.0 | 0.375 | 0.0109 | 0.614 | 0.0693 | 5.99 | 7.56 |
| 27 | 32.0 | 0.416 | 0.00372 | 0.580 | 0.128 | 3.77 | 7.06 |

## h. Anomalies

- none flagged
