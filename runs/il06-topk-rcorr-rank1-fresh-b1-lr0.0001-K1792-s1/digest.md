# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s1

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.39% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.434 against train_kl_window_mean 0.435 over the last 10% of steps (-0.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.432 | 0.436 [-0.9%] | - | 0.363 [+19.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.432 | 0.428 [+0.9%] | - | 0.360 [+20.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.432 | 0.428 [+0.9%] | - | 0.360 [+20.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1791 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 350: spike: one training batch at 1.67 nats against a mean of 0.650 before it
- step 1450: spike: one training batch at 1.52 nats against a mean of 0.593 before it
- step 1650: spike: one training batch at 1.46 nats against a mean of 0.565 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.428 nats
- step 5000: kept set never stops changing (final rate 0.232 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.88 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.29 | 2.36 | 1790 | 1.00 | 0.149 | 0.00330 |
| 20 | 1.49 | 1.75 | 1790 | 1.00 | 0.386 | 0.00813 |
| 40 | 1.05 | 1.09 | 1790 | 1.00 | 0.810 | 0.0152 |
| 60 | 0.903 | 0.925 | 1790 | 1.00 | 1.14 | 0.0181 |
| 120 | 0.790 | 0.785 | 1790 | 1.00 | 2.38 | 0.0239 |
| 220 | 0.695 | 0.713 | 1790 | 1.00 | 3.93 | 0.0288 |
| 420 | 0.650 | 0.684 | 1790 | 1.00 | 6.41 | 0.0368 |
| 800 | 0.626 | 0.624 | 1790 | 1.00 | 9.83 | 0.0460 |
| 1450 | 0.580 | 0.640 | 1790 | 1.00 | 13.3 | 0.0556 |
| 2700 | 0.502 | 0.483 | 1790 | 1.00 | 16.6 | 0.0640 |
| 5000 | 0.432 | 0.438 | 1790 | 1.00 | 17.8 | 0.0681 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.490 | 0.300 | 0.210 | 0.0910 | 2.09 | 1.70 |
| 1 | 64.0 | 0.443 | 0.278 | 0.279 | 0.0716 | 2.42 | 2.06 |
| 2 | 64.0 | 0.457 | 0.289 | 0.254 | 0.0793 | 2.92 | 2.40 |
| 3 | 64.0 | 0.540 | 0.248 | 0.212 | 0.0723 | 2.91 | 2.51 |
| 4 | 64.0 | 0.601 | 0.250 | 0.150 | 0.0645 | 3.19 | 2.51 |
| 5 | 64.0 | 0.602 | 0.251 | 0.147 | 0.0586 | 3.12 | 2.47 |
| 6 | 64.0 | 0.655 | 0.240 | 0.106 | 0.0537 | 3.30 | 2.54 |
| 7 | 64.0 | 0.644 | 0.228 | 0.128 | 0.0383 | 3.16 | 2.58 |
| 8 | 64.0 | 0.645 | 0.226 | 0.129 | 0.0329 | 3.29 | 2.58 |
| 9 | 64.0 | 0.629 | 0.208 | 0.163 | 0.0306 | 3.08 | 2.62 |
| 10 | 64.0 | 0.573 | 0.195 | 0.233 | 0.0331 | 3.09 | 2.70 |
| 11 | 64.0 | 0.629 | 0.205 | 0.166 | 0.0287 | 3.09 | 2.74 |
| 12 | 64.0 | 0.625 | 0.197 | 0.177 | 0.0256 | 3.14 | 2.77 |
| 13 | 64.0 | 0.634 | 0.198 | 0.168 | 0.0222 | 3.20 | 2.85 |
| 14 | 64.0 | 0.639 | 0.191 | 0.170 | 0.0236 | 3.18 | 2.92 |
| 15 | 64.0 | 0.606 | 0.175 | 0.220 | 0.0283 | 3.17 | 3.06 |
| 16 | 64.0 | 0.680 | 0.138 | 0.183 | 0.0406 | 3.23 | 3.22 |
| 17 | 64.0 | 0.692 | 0.112 | 0.196 | 0.0274 | 3.59 | 3.32 |
| 18 | 64.0 | 0.688 | 0.109 | 0.203 | 0.0303 | 3.63 | 3.54 |
| 19 | 64.0 | 0.680 | 0.0871 | 0.233 | 0.0424 | 3.56 | 3.73 |
| 20 | 64.0 | 0.644 | 0.0736 | 0.282 | 0.0333 | 3.74 | 3.88 |
| 21 | 64.0 | 0.629 | 0.0552 | 0.316 | 0.0307 | 3.78 | 4.02 |
| 22 | 64.0 | 0.591 | 0.0483 | 0.360 | 0.0237 | 3.95 | 4.07 |
| 23 | 64.0 | 0.619 | 0.0466 | 0.335 | 0.0231 | 4.17 | 4.13 |
| 24 | 64.0 | 0.561 | 0.0372 | 0.402 | 0.0243 | 4.16 | 4.24 |
| 25 | 64.0 | 0.568 | 0.0397 | 0.392 | 0.0309 | 4.23 | 4.45 |
| 26 | 64.0 | 0.575 | 0.0360 | 0.389 | 0.0445 | 4.04 | 4.66 |
| 27 | 64.0 | 0.426 | 0.0141 | 0.560 | 0.0535 | 2.92 | 4.47 |

## h. Anomalies

- none flagged
