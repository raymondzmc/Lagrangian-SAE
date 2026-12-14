# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s0

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s0
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- test KL within 2% of top-k + trained correction at this count and seed (0.5455 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.4557)

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.19% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.541 against train_kl_window_mean 0.549 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.549 | 0.549 [-0.0%] | - | 0.462 [+18.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.540 | 0.539 [+0.1%] | - | 0.441 [+22.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.540 | 0.539 [+0.1%] | - | 0.445 [+21.5%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 888.7 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1650: spike: one training batch at 1.55 nats against a mean of 0.718 before it
- step 1800: spike: one training batch at 1.41 nats against a mean of 0.694 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 4550: best validation_kl on the probe batch: 0.539 nats
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.95 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.20 | 3.48 | 896 | 1.00 | 0.156 | 0.00391 |
| 20 | 2.43 | 2.70 | 896 | 1.00 | 0.422 | 0.00979 |
| 40 | 1.46 | 1.70 | 896 | 1.00 | 0.910 | 0.0186 |
| 60 | 1.25 | 1.32 | 896 | 1.00 | 1.35 | 0.0229 |
| 120 | 1.05 | 1.06 | 896 | 1.00 | 2.59 | 0.0284 |
| 220 | 0.898 | 0.907 | 896 | 1.00 | 4.20 | 0.0347 |
| 420 | 0.869 | 0.850 | 896 | 1.00 | 6.76 | 0.0432 |
| 800 | 0.762 | 0.748 | 896 | 1.00 | 9.83 | 0.0518 |
| 1450 | 0.705 | 0.727 | 896 | 1.00 | 13.7 | 0.0626 |
| 2700 | 0.640 | 0.651 | 896 | 1.00 | 17.9 | 0.0739 |
| 5000 | 0.540 | 0.532 | 896 | 1.00 | 19.3 | 0.0790 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.465 | 0.322 | 0.213 | 0.106 | 2.14 | 1.78 |
| 1 | 32.0 | 0.431 | 0.285 | 0.283 | 0.0750 | 2.37 | 1.95 |
| 2 | 32.0 | 0.446 | 0.326 | 0.228 | 0.0925 | 2.98 | 2.50 |
| 3 | 32.0 | 0.518 | 0.268 | 0.214 | 0.0806 | 3.33 | 2.70 |
| 4 | 32.0 | 0.583 | 0.264 | 0.153 | 0.0741 | 3.35 | 2.69 |
| 5 | 32.0 | 0.575 | 0.265 | 0.160 | 0.0644 | 3.35 | 2.60 |
| 6 | 32.0 | 0.629 | 0.258 | 0.112 | 0.0615 | 3.52 | 2.66 |
| 7 | 32.0 | 0.622 | 0.243 | 0.135 | 0.0457 | 3.43 | 2.68 |
| 8 | 32.0 | 0.615 | 0.246 | 0.139 | 0.0390 | 3.49 | 2.67 |
| 9 | 32.0 | 0.594 | 0.229 | 0.177 | 0.0382 | 3.28 | 2.72 |
| 10 | 32.0 | 0.532 | 0.216 | 0.252 | 0.0386 | 3.18 | 2.81 |
| 11 | 32.0 | 0.575 | 0.237 | 0.188 | 0.0345 | 3.21 | 2.86 |
| 12 | 32.0 | 0.574 | 0.234 | 0.192 | 0.0308 | 3.21 | 2.90 |
| 13 | 32.0 | 0.581 | 0.233 | 0.186 | 0.0274 | 3.26 | 2.98 |
| 14 | 32.0 | 0.589 | 0.225 | 0.185 | 0.0283 | 3.31 | 3.05 |
| 15 | 32.0 | 0.555 | 0.207 | 0.238 | 0.0352 | 3.32 | 3.23 |
| 16 | 32.0 | 0.620 | 0.168 | 0.212 | 0.0545 | 3.46 | 3.42 |
| 17 | 32.0 | 0.657 | 0.125 | 0.218 | 0.0361 | 3.89 | 3.53 |
| 18 | 32.0 | 0.642 | 0.125 | 0.233 | 0.0406 | 3.88 | 3.82 |
| 19 | 32.0 | 0.629 | 0.103 | 0.268 | 0.0567 | 3.79 | 4.11 |
| 20 | 32.0 | 0.596 | 0.0898 | 0.315 | 0.0482 | 4.22 | 4.37 |
| 21 | 32.0 | 0.583 | 0.0683 | 0.349 | 0.0458 | 4.33 | 4.62 |
| 22 | 32.0 | 0.544 | 0.0606 | 0.395 | 0.0376 | 4.52 | 4.73 |
| 23 | 32.0 | 0.568 | 0.0591 | 0.373 | 0.0399 | 4.73 | 4.84 |
| 24 | 32.0 | 0.512 | 0.0470 | 0.441 | 0.0370 | 4.64 | 5.00 |
| 25 | 32.0 | 0.514 | 0.0496 | 0.437 | 0.0456 | 4.71 | 5.25 |
| 26 | 32.0 | 0.512 | 0.0440 | 0.444 | 0.0692 | 4.51 | 5.48 |
| 27 | 32.0 | 0.400 | 0.0165 | 0.584 | 0.0841 | 3.10 | 5.29 |

## h. Anomalies

- none flagged
