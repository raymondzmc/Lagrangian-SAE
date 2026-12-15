# Digest: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s1

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s1
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.700 against train_kl_window_mean 0.729 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.723 | 0.742 [-2.6%] | - | 0.638 [+13.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.699 | 0.704 [-0.6%] | - | 0.607 [+15.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.699 | 0.704 [-0.6%] | - | 0.616 [+13.5%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 853.4 |
| trained numbers (count) | 235397120 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2050: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 3.30 nats against a mean of 0.869 before it
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3250: spike: one training batch at 2.38 nats against a mean of 0.769 before it
- step 3950: spike: one training batch at 2.45 nats against a mean of 0.800 before it
- step 4750: best validation_kl on the probe batch: 0.684 nats
- step 5000: kept set never stops changing (final rate 0.311 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000136)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.80 | - | 896 | 1.00 | 0 | 0 |
| 10 | 5.16 | 5.89 | 896 | 1.00 | 0.252 | 0.00169 |
| 20 | 4.32 | 4.32 | 896 | 1.00 | 0.595 | 0.00352 |
| 40 | 2.26 | 2.53 | 896 | 1.00 | 1.24 | 0.00728 |
| 60 | 1.51 | 1.69 | 896 | 1.00 | 1.89 | 0.00959 |
| 120 | 1.21 | 1.19 | 896 | 1.00 | 3.83 | 0.0120 |
| 220 | 1.06 | 1.19 | 896 | 1.00 | 6.61 | 0.0148 |
| 420 | 0.952 | 0.969 | 896 | 1.00 | 10.4 | 0.0165 |
| 800 | 0.880 | 0.951 | 896 | 1.00 | 15.5 | 0.0197 |
| 1450 | 0.975 | 0.919 | 896 | 1.00 | 21.7 | 0.0239 |
| 2700 | 0.808 | 0.832 | 896 | 1.00 | 28.8 | 0.0286 |
| 5000 | 0.699 | 0.732 | 896 | 1.00 | 30.9 | 0.0300 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.485 | 0.305 | 0.210 | 0.0954 | 3.17 | 3.15 |
| 1 | 32.0 | 0.435 | 0.277 | 0.288 | 0.0763 | 4.83 | 3.97 |
| 2 | 32.0 | 0.536 | 0.293 | 0.171 | 0.0895 | 5.20 | 4.22 |
| 3 | 32.0 | 0.517 | 0.226 | 0.257 | 0.0785 | 5.42 | 4.36 |
| 4 | 32.0 | 0.632 | 0.221 | 0.147 | 0.0749 | 5.64 | 4.20 |
| 5 | 32.0 | 0.662 | 0.214 | 0.124 | 0.0682 | 5.48 | 4.09 |
| 6 | 32.0 | 0.692 | 0.198 | 0.110 | 0.0634 | 5.63 | 4.09 |
| 7 | 32.0 | 0.689 | 0.190 | 0.121 | 0.0517 | 5.27 | 4.12 |
| 8 | 32.0 | 0.698 | 0.182 | 0.120 | 0.0484 | 5.47 | 4.09 |
| 9 | 32.0 | 0.676 | 0.155 | 0.170 | 0.0505 | 5.23 | 4.19 |
| 10 | 32.0 | 0.597 | 0.128 | 0.275 | 0.0480 | 5.15 | 4.35 |
| 11 | 32.0 | 0.686 | 0.143 | 0.171 | 0.0389 | 5.38 | 4.50 |
| 12 | 32.0 | 0.703 | 0.147 | 0.150 | 0.0353 | 5.41 | 4.58 |
| 13 | 32.0 | 0.703 | 0.143 | 0.154 | 0.0302 | 5.45 | 4.68 |
| 14 | 32.0 | 0.719 | 0.132 | 0.149 | 0.0300 | 5.64 | 4.81 |
| 15 | 32.0 | 0.684 | 0.118 | 0.198 | 0.0320 | 5.54 | 5.11 |
| 16 | 32.0 | 0.745 | 0.0793 | 0.175 | 0.0550 | 5.95 | 5.41 |
| 17 | 32.0 | 0.727 | 0.0593 | 0.213 | 0.0345 | 6.15 | 5.43 |
| 18 | 32.0 | 0.722 | 0.0539 | 0.225 | 0.0346 | 6.35 | 5.83 |
| 19 | 32.0 | 0.731 | 0.0401 | 0.229 | 0.0439 | 6.61 | 6.08 |
| 20 | 32.0 | 0.669 | 0.0329 | 0.299 | 0.0379 | 6.94 | 6.80 |
| 21 | 32.0 | 0.668 | 0.0267 | 0.306 | 0.0378 | 7.18 | 7.11 |
| 22 | 32.0 | 0.618 | 0.0232 | 0.359 | 0.0334 | 7.11 | 7.37 |
| 23 | 32.0 | 0.621 | 0.0225 | 0.356 | 0.0280 | 7.33 | 7.40 |
| 24 | 32.0 | 0.530 | 0.0165 | 0.453 | 0.0364 | 6.81 | 7.58 |
| 25 | 32.0 | 0.518 | 0.0150 | 0.467 | 0.0479 | 6.88 | 7.80 |
| 26 | 32.0 | 0.378 | 0.0114 | 0.611 | 0.0699 | 6.10 | 7.85 |
| 27 | 32.0 | 0.419 | 0.00392 | 0.577 | 0.143 | 3.91 | 7.30 |

## h. Anomalies

- none flagged
