# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.78% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.441 against train_kl_window_mean 0.442 over the last 10% of steps (-0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.444 | 0.430 [+3.2%] | - | 0.361 [+23.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.432 | 0.422 [+2.4%] | - | 0.358 [+20.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.432 | 0.422 [+2.4%] | - | 0.352 [+23.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1787 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 1.82 nats against a mean of 0.653 before it
- step 2350: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 3250: spike: one training batch at 1.79 nats against a mean of 0.496 before it
- step 4250: spike: one training batch at 1.01 nats against a mean of 0.460 before it
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.432 nats
- step 5000: kept set never stops changing (final rate 0.212 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.36 | 2.23 | 1790 | 1.00 | 0.168 | 0.00378 |
| 20 | 1.65 | 1.73 | 1790 | 1.00 | 0.422 | 0.00868 |
| 40 | 1.03 | 1.09 | 1790 | 1.00 | 0.889 | 0.0160 |
| 60 | 0.895 | 0.906 | 1790 | 1.00 | 1.26 | 0.0189 |
| 120 | 0.756 | 0.768 | 1790 | 1.00 | 2.61 | 0.0246 |
| 220 | 0.716 | 0.689 | 1790 | 1.00 | 4.43 | 0.0308 |
| 420 | 0.702 | 0.662 | 1790 | 1.00 | 6.74 | 0.0375 |
| 800 | 0.591 | 0.648 | 1790 | 1.00 | 10.1 | 0.0471 |
| 1450 | 0.564 | 0.561 | 1790 | 1.00 | 13.6 | 0.0559 |
| 2700 | 0.499 | 0.506 | 1790 | 1.00 | 17.1 | 0.0656 |
| 5000 | 0.432 | 0.443 | 1790 | 1.00 | 18.5 | 0.0708 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.441 | 0.368 | 0.191 | 0.111 | 2.75 | 2.27 |
| 1 | 64.0 | 0.419 | 0.334 | 0.248 | 0.448 | 3.00 | 2.43 |
| 2 | 64.0 | 0.455 | 0.325 | 0.220 | 0.0948 | 3.14 | 2.60 |
| 3 | 64.0 | 0.532 | 0.263 | 0.205 | 0.0746 | 3.25 | 2.68 |
| 4 | 64.0 | 0.599 | 0.255 | 0.145 | 0.0694 | 3.27 | 2.69 |
| 5 | 64.0 | 0.596 | 0.259 | 0.145 | 0.0618 | 3.27 | 2.63 |
| 6 | 64.0 | 0.648 | 0.249 | 0.103 | 0.0563 | 3.43 | 2.71 |
| 7 | 64.0 | 0.640 | 0.234 | 0.126 | 0.0410 | 3.37 | 2.74 |
| 8 | 64.0 | 0.638 | 0.234 | 0.129 | 0.0362 | 3.45 | 2.72 |
| 9 | 64.0 | 0.624 | 0.215 | 0.160 | 0.0309 | 3.28 | 2.74 |
| 10 | 64.0 | 0.569 | 0.200 | 0.231 | 0.0334 | 3.20 | 2.83 |
| 11 | 64.0 | 0.628 | 0.208 | 0.163 | 0.0289 | 3.27 | 2.86 |
| 12 | 64.0 | 0.623 | 0.203 | 0.174 | 0.0263 | 3.30 | 2.90 |
| 13 | 64.0 | 0.632 | 0.203 | 0.166 | 0.0231 | 3.34 | 2.98 |
| 14 | 64.0 | 0.641 | 0.194 | 0.165 | 0.0245 | 3.34 | 3.04 |
| 15 | 64.0 | 0.604 | 0.178 | 0.218 | 0.0303 | 3.32 | 3.19 |
| 16 | 64.0 | 0.676 | 0.141 | 0.182 | 0.0411 | 3.34 | 3.38 |
| 17 | 64.0 | 0.692 | 0.113 | 0.195 | 0.0286 | 3.65 | 3.46 |
| 18 | 64.0 | 0.688 | 0.110 | 0.202 | 0.0309 | 3.66 | 3.66 |
| 19 | 64.0 | 0.682 | 0.0889 | 0.229 | 0.0424 | 3.62 | 3.88 |
| 20 | 64.0 | 0.649 | 0.0757 | 0.275 | 0.0340 | 3.78 | 4.01 |
| 21 | 64.0 | 0.635 | 0.0559 | 0.310 | 0.0307 | 3.82 | 4.14 |
| 22 | 64.0 | 0.600 | 0.0494 | 0.351 | 0.0245 | 3.99 | 4.17 |
| 23 | 64.0 | 0.622 | 0.0473 | 0.331 | 0.0224 | 4.17 | 4.22 |
| 24 | 64.0 | 0.567 | 0.0377 | 0.395 | 0.0243 | 4.19 | 4.32 |
| 25 | 64.0 | 0.571 | 0.0401 | 0.389 | 0.0317 | 4.26 | 4.53 |
| 26 | 64.0 | 0.577 | 0.0366 | 0.386 | 0.0454 | 4.07 | 4.72 |
| 27 | 64.0 | 0.435 | 0.0145 | 0.551 | 0.0552 | 2.97 | 4.52 |

## h. Anomalies

- layer 1 alone costs 0.448 nats, 13.2 times the median layer
