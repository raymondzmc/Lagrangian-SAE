# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s1

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K896-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s1
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.67% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.551 against train_kl_window_mean 0.549 over the last 10% of steps (+0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.547 | 0.552 [-1.0%] | - | 0.455 [+20.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.542 | 0.549 [-1.3%] | - | 0.436 [+24.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.542 | 0.549 [-1.3%] | - | 0.435 [+24.5%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 899.6 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 600: spike: one training batch at 2.02 nats against a mean of 0.813 before it
- step 1450: spike: one training batch at 1.47 nats against a mean of 0.710 before it
- step 1500: spike: one training batch at 1.59 nats against a mean of 0.766 before it
- step 2300: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.541 nats
- step 5000: kept set never stops changing (final rate 0.244 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.99 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.12 | 3.52 | 896 | 1.00 | 0.154 | 0.00386 |
| 20 | 2.34 | 2.66 | 896 | 1.00 | 0.418 | 0.00986 |
| 40 | 1.44 | 1.51 | 896 | 1.00 | 0.902 | 0.0185 |
| 60 | 1.22 | 1.25 | 896 | 1.00 | 1.27 | 0.0219 |
| 120 | 1.03 | 1.04 | 896 | 1.00 | 2.54 | 0.0284 |
| 220 | 0.917 | 0.928 | 896 | 1.00 | 4.13 | 0.0344 |
| 420 | 0.854 | 0.884 | 896 | 1.00 | 6.60 | 0.0426 |
| 800 | 0.782 | 0.774 | 896 | 1.00 | 9.78 | 0.0516 |
| 1450 | 0.695 | 0.766 | 896 | 1.00 | 13.7 | 0.0622 |
| 2700 | 0.624 | 0.600 | 896 | 1.00 | 17.6 | 0.0731 |
| 5000 | 0.542 | 0.553 | 896 | 1.00 | 19.1 | 0.0788 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.460 | 0.331 | 0.209 | 0.106 | 2.17 | 1.80 |
| 1 | 32.0 | 0.426 | 0.294 | 0.280 | 0.0797 | 2.52 | 2.07 |
| 2 | 32.0 | 0.434 | 0.310 | 0.256 | 0.0885 | 2.91 | 2.41 |
| 3 | 32.0 | 0.520 | 0.265 | 0.215 | 0.0791 | 3.21 | 2.56 |
| 4 | 32.0 | 0.585 | 0.261 | 0.154 | 0.0710 | 3.31 | 2.53 |
| 5 | 32.0 | 0.577 | 0.267 | 0.156 | 0.0657 | 3.29 | 2.46 |
| 6 | 32.0 | 0.631 | 0.257 | 0.112 | 0.0615 | 3.43 | 2.50 |
| 7 | 32.0 | 0.625 | 0.240 | 0.135 | 0.0443 | 3.34 | 2.52 |
| 8 | 32.0 | 0.620 | 0.242 | 0.138 | 0.0376 | 3.39 | 2.52 |
| 9 | 32.0 | 0.597 | 0.226 | 0.176 | 0.0376 | 3.17 | 2.59 |
| 10 | 32.0 | 0.536 | 0.213 | 0.252 | 0.0380 | 3.12 | 2.69 |
| 11 | 32.0 | 0.580 | 0.234 | 0.186 | 0.0350 | 3.14 | 2.74 |
| 12 | 32.0 | 0.578 | 0.229 | 0.193 | 0.0301 | 3.20 | 2.79 |
| 13 | 32.0 | 0.583 | 0.230 | 0.187 | 0.0270 | 3.25 | 2.88 |
| 14 | 32.0 | 0.588 | 0.224 | 0.188 | 0.0283 | 3.26 | 2.95 |
| 15 | 32.0 | 0.556 | 0.203 | 0.240 | 0.0346 | 3.31 | 3.13 |
| 16 | 32.0 | 0.624 | 0.166 | 0.210 | 0.0541 | 3.39 | 3.32 |
| 17 | 32.0 | 0.661 | 0.124 | 0.215 | 0.0356 | 3.84 | 3.46 |
| 18 | 32.0 | 0.645 | 0.124 | 0.230 | 0.0396 | 3.88 | 3.79 |
| 19 | 32.0 | 0.631 | 0.104 | 0.266 | 0.0572 | 3.75 | 4.06 |
| 20 | 32.0 | 0.593 | 0.0894 | 0.317 | 0.0483 | 4.16 | 4.32 |
| 21 | 32.0 | 0.582 | 0.0680 | 0.350 | 0.0458 | 4.28 | 4.57 |
| 22 | 32.0 | 0.542 | 0.0598 | 0.398 | 0.0367 | 4.49 | 4.69 |
| 23 | 32.0 | 0.571 | 0.0592 | 0.370 | 0.0385 | 4.71 | 4.82 |
| 24 | 32.0 | 0.513 | 0.0463 | 0.440 | 0.0362 | 4.65 | 4.99 |
| 25 | 32.0 | 0.515 | 0.0490 | 0.437 | 0.0445 | 4.70 | 5.25 |
| 26 | 32.0 | 0.512 | 0.0441 | 0.444 | 0.0693 | 4.50 | 5.50 |
| 27 | 32.0 | 0.395 | 0.0166 | 0.589 | 0.0851 | 3.11 | 5.32 |

## h. Anomalies

- none flagged
