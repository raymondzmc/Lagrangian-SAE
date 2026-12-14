# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s0

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s0
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- test KL within 2% of top-k + trained correction at this count and seed (0.3317 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.2856)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.76% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.329 against train_kl_window_mean 0.339 over the last 10% of steps (-3.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.339 | 0.338 [+0.3%] | - | 0.291 [+16.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.323 | 0.326 [-0.9%] | - | 0.278 [+16.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.323 | 0.326 [-0.9%] | - | 0.277 [+16.5%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3546 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1800: output_share_from_bypass at 90% of its final value
- step 1800: spike: one training batch at 1.35 nats against a mean of 0.464 before it
- step 1850: spike: one training batch at 1.62 nats against a mean of 0.478 before it
- step 2000: re-mixing matrix at 90% of its final change
- step 2000: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.20 nats against a mean of 0.408 before it
- step 4900: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.323 nats
- step 5000: kept set never stops changing (final rate 0.191 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.80 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.24 | 1.31 | 3580 | 1.00 | 0.162 | 0.00333 |
| 20 | 0.869 | 1.03 | 3580 | 1.00 | 0.397 | 0.00742 |
| 40 | 0.681 | 0.806 | 3580 | 1.00 | 0.835 | 0.0131 |
| 60 | 0.637 | 0.648 | 3580 | 1.00 | 1.32 | 0.0163 |
| 120 | 0.537 | 0.583 | 3580 | 1.00 | 2.73 | 0.0217 |
| 220 | 0.509 | 0.523 | 3580 | 1.00 | 4.50 | 0.0276 |
| 420 | 0.494 | 0.481 | 3580 | 1.00 | 6.89 | 0.0345 |
| 800 | 0.470 | 0.457 | 3580 | 1.00 | 9.91 | 0.0428 |
| 1450 | 0.473 | 0.460 | 3580 | 1.00 | 13.5 | 0.0517 |
| 2700 | 0.389 | 0.415 | 3580 | 1.00 | 17.6 | 0.0612 |
| 5000 | 0.323 | 0.326 | 3580 | 1.00 | 18.3 | 0.0634 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.476 | 0.331 | 0.193 | 0.0897 | 2.44 | 2.07 |
| 1 | 128 | 0.444 | 0.304 | 0.253 | 0.0729 | 3.13 | 2.52 |
| 2 | 128 | 0.488 | 0.304 | 0.208 | 0.0801 | 3.42 | 2.80 |
| 3 | 128 | 0.547 | 0.259 | 0.194 | 0.0646 | 3.54 | 2.86 |
| 4 | 128 | 0.604 | 0.258 | 0.139 | 0.0620 | 3.35 | 2.92 |
| 5 | 128 | 0.609 | 0.254 | 0.137 | 0.0541 | 3.34 | 2.88 |
| 6 | 128 | 0.659 | 0.244 | 0.0971 | 0.0478 | 3.53 | 2.98 |
| 7 | 128 | 0.650 | 0.231 | 0.119 | 0.0357 | 3.48 | 3.02 |
| 8 | 128 | 0.649 | 0.231 | 0.120 | 0.0298 | 3.54 | 3.02 |
| 9 | 128 | 0.638 | 0.213 | 0.149 | 0.0294 | 3.45 | 3.04 |
| 10 | 128 | 0.596 | 0.193 | 0.210 | 0.0311 | 3.37 | 3.07 |
| 11 | 128 | 0.656 | 0.193 | 0.151 | 0.0245 | 3.39 | 3.08 |
| 12 | 128 | 0.648 | 0.190 | 0.163 | 0.0224 | 3.42 | 3.11 |
| 13 | 128 | 0.660 | 0.191 | 0.148 | 0.0194 | 3.44 | 3.16 |
| 14 | 128 | 0.671 | 0.178 | 0.151 | 0.0208 | 3.43 | 3.21 |
| 15 | 128 | 0.640 | 0.164 | 0.197 | 0.0248 | 3.45 | 3.33 |
| 16 | 128 | 0.716 | 0.124 | 0.160 | 0.0309 | 3.45 | 3.46 |
| 17 | 128 | 0.713 | 0.106 | 0.181 | 0.0215 | 3.61 | 3.50 |
| 18 | 128 | 0.720 | 0.0979 | 0.182 | 0.0216 | 3.59 | 3.58 |
| 19 | 128 | 0.716 | 0.0774 | 0.206 | 0.0285 | 3.50 | 3.72 |
| 20 | 128 | 0.687 | 0.0642 | 0.249 | 0.0212 | 3.54 | 3.77 |
| 21 | 128 | 0.670 | 0.0463 | 0.284 | 0.0188 | 3.50 | 3.79 |
| 22 | 128 | 0.633 | 0.0408 | 0.327 | 0.0144 | 3.62 | 3.75 |
| 23 | 128 | 0.649 | 0.0383 | 0.313 | 0.0142 | 3.73 | 3.77 |
| 24 | 128 | 0.594 | 0.0309 | 0.375 | 0.0140 | 3.78 | 3.82 |
| 25 | 128 | 0.613 | 0.0327 | 0.354 | 0.0204 | 3.84 | 3.94 |
| 26 | 128 | 0.621 | 0.0294 | 0.350 | 0.0282 | 3.63 | 4.06 |
| 27 | 128 | 0.442 | 0.0120 | 0.546 | 0.0366 | 2.79 | 3.85 |

## h. Anomalies

- none flagged
