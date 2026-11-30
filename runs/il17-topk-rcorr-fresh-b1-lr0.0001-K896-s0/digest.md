# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s0

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s0
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: top-k with the correction, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.664 against train_kl_window_mean 0.716 over the last 10% of steps (-7.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.717 | 0.717 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.663 | 0.663 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.663 | 0.663 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1450: spike: one training batch at 2.59 nats against a mean of 0.927 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 3650: spike: one training batch at 3.27 nats against a mean of 0.767 before it
- step 4200: spike: one training batch at 2.54 nats against a mean of 0.728 before it
- step 4400: best validation_kl on the probe batch: 0.651 nats
- step 5000: kept set never stops changing (final rate 0.323 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000116)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.39 | - | 896 | 1.00 | 0 | 0 |
| 10 | 5.43 | 6.32 | 896 | 1.00 | 0.247 | 0.00170 |
| 20 | 4.55 | 4.80 | 896 | 1.00 | 0.541 | 0.00318 |
| 40 | 3.48 | 3.33 | 896 | 1.00 | 1.08 | 0.00631 |
| 60 | 1.81 | 2.26 | 896 | 1.00 | 1.64 | 0.00916 |
| 120 | 1.26 | 1.35 | 896 | 1.00 | 3.39 | 0.0119 |
| 220 | 1.08 | 1.19 | 896 | 1.00 | 5.60 | 0.0134 |
| 420 | 0.964 | 1.03 | 896 | 1.00 | 8.81 | 0.0154 |
| 800 | 0.907 | 0.967 | 896 | 1.00 | 13.4 | 0.0180 |
| 1450 | 0.858 | 0.948 | 896 | 1.00 | 19.6 | 0.0223 |
| 2700 | 0.737 | 0.775 | 896 | 1.00 | 25.4 | 0.0251 |
| 5000 | 0.663 | 0.724 | 896 | 1.00 | 27.6 | 0.0271 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.530 | 0.237 | 0.233 | 0.0841 | 2.18 | 2.12 |
| 1 | 32.0 | 0.433 | 0.239 | 0.328 | 0.0519 | 3.22 | 2.84 |
| 2 | 32.0 | 0.582 | 0.240 | 0.178 | 0.0881 | 4.10 | 3.37 |
| 3 | 32.0 | 0.511 | 0.201 | 0.288 | 0.0750 | 4.49 | 3.42 |
| 4 | 32.0 | 0.640 | 0.198 | 0.162 | 0.0735 | 4.80 | 3.34 |
| 5 | 32.0 | 0.677 | 0.189 | 0.134 | 0.0667 | 4.42 | 3.26 |
| 6 | 32.0 | 0.703 | 0.178 | 0.120 | 0.0602 | 4.87 | 3.32 |
| 7 | 32.0 | 0.699 | 0.170 | 0.131 | 0.0510 | 4.66 | 3.36 |
| 8 | 32.0 | 0.710 | 0.162 | 0.128 | 0.0462 | 4.61 | 3.35 |
| 9 | 32.0 | 0.682 | 0.139 | 0.179 | 0.0472 | 4.39 | 3.45 |
| 10 | 32.0 | 0.597 | 0.115 | 0.289 | 0.0479 | 4.47 | 3.60 |
| 11 | 32.0 | 0.692 | 0.127 | 0.181 | 0.0390 | 4.43 | 3.71 |
| 12 | 32.0 | 0.707 | 0.134 | 0.159 | 0.0353 | 4.67 | 3.89 |
| 13 | 32.0 | 0.709 | 0.130 | 0.161 | 0.0285 | 4.54 | 3.99 |
| 14 | 32.0 | 0.724 | 0.122 | 0.154 | 0.0291 | 4.81 | 4.14 |
| 15 | 32.0 | 0.682 | 0.111 | 0.208 | 0.0311 | 4.77 | 4.47 |
| 16 | 32.0 | 0.742 | 0.0749 | 0.184 | 0.0571 | 5.35 | 4.71 |
| 17 | 32.0 | 0.718 | 0.0556 | 0.226 | 0.0327 | 5.44 | 4.76 |
| 18 | 32.0 | 0.715 | 0.0495 | 0.235 | 0.0339 | 5.50 | 5.01 |
| 19 | 32.0 | 0.722 | 0.0363 | 0.242 | 0.0425 | 5.82 | 5.27 |
| 20 | 32.0 | 0.657 | 0.0315 | 0.312 | 0.0371 | 6.61 | 6.45 |
| 21 | 32.0 | 0.658 | 0.0264 | 0.315 | 0.0386 | 6.92 | 6.84 |
| 22 | 32.0 | 0.611 | 0.0232 | 0.366 | 0.0332 | 7.01 | 7.24 |
| 23 | 32.0 | 0.611 | 0.0222 | 0.366 | 0.0284 | 7.22 | 7.24 |
| 24 | 32.0 | 0.518 | 0.0163 | 0.466 | 0.0364 | 6.72 | 7.34 |
| 25 | 32.0 | 0.514 | 0.0147 | 0.471 | 0.0473 | 6.71 | 7.58 |
| 26 | 32.0 | 0.376 | 0.0112 | 0.613 | 0.0690 | 5.92 | 7.64 |
| 27 | 32.0 | 0.424 | 0.00370 | 0.572 | 0.136 | 3.73 | 7.09 |

## h. Anomalies

- none flagged
