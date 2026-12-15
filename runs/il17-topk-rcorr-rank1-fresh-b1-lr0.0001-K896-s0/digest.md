# Digest: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s0

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s0
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s0
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.59% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.659 against train_kl_window_mean 0.713 over the last 10% of steps (-7.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.715 | 0.717 [-0.3%] | - | 0.635 [+12.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.651 | 0.663 [-1.7%] | - | 0.606 [+7.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.651 | 0.663 [-1.7%] | - | 0.614 [+6.0%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 868.3 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1150: spike: one training batch at 2.79 nats against a mean of 0.926 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2600: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 3650: spike: one training batch at 2.34 nats against a mean of 0.773 before it
- step 4900: best validation_kl on the probe batch: 0.651 nats
- step 5000: kept set never stops changing (final rate 0.339 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000120)
- step 5000: spike: one training batch at 2.20 nats against a mean of 0.701 before it

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.39 | - | 896 | 1.00 | 0 | 0 |
| 10 | 5.41 | 6.32 | 896 | 1.00 | 0.247 | 0.00170 |
| 20 | 4.54 | 4.81 | 896 | 1.00 | 0.541 | 0.00320 |
| 40 | 3.57 | 3.38 | 896 | 1.00 | 1.08 | 0.00631 |
| 60 | 1.85 | 2.28 | 896 | 1.00 | 1.64 | 0.00908 |
| 120 | 1.23 | 1.35 | 896 | 1.00 | 3.39 | 0.0118 |
| 220 | 1.08 | 1.19 | 896 | 1.00 | 5.56 | 0.0133 |
| 420 | 0.975 | 1.05 | 896 | 1.00 | 8.73 | 0.0153 |
| 800 | 0.909 | 0.969 | 896 | 1.00 | 13.3 | 0.0180 |
| 1450 | 0.830 | 0.922 | 896 | 1.00 | 19.5 | 0.0218 |
| 2700 | 0.707 | 0.773 | 896 | 1.00 | 25.2 | 0.0252 |
| 5000 | 0.651 | 0.736 | 896 | 1.00 | 27.6 | 0.0271 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.549 | 0.211 | 0.241 | 0.0942 | 1.79 | 1.73 |
| 1 | 32.0 | 0.438 | 0.226 | 0.337 | 0.0522 | 3.09 | 2.71 |
| 2 | 32.0 | 0.542 | 0.258 | 0.200 | 0.0894 | 4.09 | 3.32 |
| 3 | 32.0 | 0.513 | 0.197 | 0.291 | 0.0749 | 4.45 | 3.38 |
| 4 | 32.0 | 0.637 | 0.198 | 0.165 | 0.0764 | 4.79 | 3.30 |
| 5 | 32.0 | 0.675 | 0.189 | 0.136 | 0.0668 | 4.40 | 3.24 |
| 6 | 32.0 | 0.701 | 0.178 | 0.121 | 0.0602 | 4.82 | 3.31 |
| 7 | 32.0 | 0.693 | 0.173 | 0.134 | 0.0490 | 4.70 | 3.34 |
| 8 | 32.0 | 0.707 | 0.164 | 0.129 | 0.0466 | 4.65 | 3.35 |
| 9 | 32.0 | 0.681 | 0.139 | 0.180 | 0.0471 | 4.43 | 3.45 |
| 10 | 32.0 | 0.594 | 0.115 | 0.291 | 0.0472 | 4.44 | 3.60 |
| 11 | 32.0 | 0.687 | 0.129 | 0.183 | 0.0384 | 4.39 | 3.72 |
| 12 | 32.0 | 0.704 | 0.135 | 0.161 | 0.0358 | 4.61 | 3.89 |
| 13 | 32.0 | 0.706 | 0.131 | 0.163 | 0.0283 | 4.51 | 4.00 |
| 14 | 32.0 | 0.724 | 0.121 | 0.155 | 0.0292 | 4.77 | 4.15 |
| 15 | 32.0 | 0.684 | 0.110 | 0.206 | 0.0313 | 4.80 | 4.48 |
| 16 | 32.0 | 0.744 | 0.0745 | 0.181 | 0.0559 | 5.34 | 4.73 |
| 17 | 32.0 | 0.717 | 0.0556 | 0.227 | 0.0321 | 5.47 | 4.78 |
| 18 | 32.0 | 0.715 | 0.0495 | 0.235 | 0.0341 | 5.49 | 5.05 |
| 19 | 32.0 | 0.721 | 0.0360 | 0.243 | 0.0431 | 5.84 | 5.29 |
| 20 | 32.0 | 0.655 | 0.0317 | 0.313 | 0.0374 | 6.65 | 6.46 |
| 21 | 32.0 | 0.657 | 0.0269 | 0.316 | 0.0398 | 6.91 | 6.85 |
| 22 | 32.0 | 0.609 | 0.0235 | 0.367 | 0.0320 | 7.02 | 7.25 |
| 23 | 32.0 | 0.612 | 0.0225 | 0.365 | 0.0284 | 7.22 | 7.25 |
| 24 | 32.0 | 0.517 | 0.0164 | 0.467 | 0.0369 | 6.71 | 7.34 |
| 25 | 32.0 | 0.514 | 0.0147 | 0.471 | 0.0476 | 6.73 | 7.59 |
| 26 | 32.0 | 0.371 | 0.0113 | 0.617 | 0.0691 | 5.91 | 7.64 |
| 27 | 32.0 | 0.420 | 0.00361 | 0.576 | 0.124 | 3.71 | 7.08 |

## h. Anomalies

- none flagged
