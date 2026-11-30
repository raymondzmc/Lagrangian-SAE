# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s1

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.65% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.433 against train_kl_window_mean 0.437 over the last 10% of steps (-1.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.436 | 0.436 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.428 | 0.428 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.428 | 0.428 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 550: spike: one training batch at 1.71 nats against a mean of 0.687 before it
- step 1100: spike: one training batch at 1.72 nats against a mean of 0.602 before it
- step 1300: spike: one training batch at 1.56 nats against a mean of 0.606 before it
- step 2150: output_share_from_bypass at 90% of its final value
- step 2300: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.428 nats
- step 5000: kept set never stops changing (final rate 0.230 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.88 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.33 | 2.36 | 1790 | 1.00 | 0.149 | 0.00332 |
| 20 | 1.48 | 1.75 | 1790 | 1.00 | 0.388 | 0.00816 |
| 40 | 1.04 | 1.08 | 1790 | 1.00 | 0.815 | 0.0153 |
| 60 | 0.895 | 0.919 | 1790 | 1.00 | 1.15 | 0.0181 |
| 120 | 0.782 | 0.785 | 1790 | 1.00 | 2.39 | 0.0239 |
| 220 | 0.709 | 0.714 | 1790 | 1.00 | 3.95 | 0.0289 |
| 420 | 0.623 | 0.674 | 1790 | 1.00 | 6.23 | 0.0355 |
| 800 | 0.617 | 0.614 | 1790 | 1.00 | 9.51 | 0.0451 |
| 1450 | 0.587 | 0.624 | 1790 | 1.00 | 14.2 | 0.0565 |
| 2700 | 0.490 | 0.489 | 1790 | 1.00 | 17.0 | 0.0634 |
| 5000 | 0.428 | 0.442 | 1790 | 1.00 | 18.2 | 0.0680 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.483 | 0.312 | 0.206 | 0.0900 | 2.13 | 1.75 |
| 1 | 64.0 | 0.440 | 0.283 | 0.277 | 0.0689 | 2.48 | 2.11 |
| 2 | 64.0 | 0.455 | 0.293 | 0.252 | 0.0753 | 2.94 | 2.44 |
| 3 | 64.0 | 0.535 | 0.255 | 0.210 | 0.0704 | 2.97 | 2.55 |
| 4 | 64.0 | 0.599 | 0.251 | 0.150 | 0.0651 | 3.30 | 2.58 |
| 5 | 64.0 | 0.601 | 0.252 | 0.147 | 0.0588 | 3.20 | 2.57 |
| 6 | 64.0 | 0.654 | 0.241 | 0.106 | 0.0534 | 3.37 | 2.64 |
| 7 | 64.0 | 0.644 | 0.229 | 0.127 | 0.0383 | 3.33 | 2.68 |
| 8 | 64.0 | 0.646 | 0.226 | 0.129 | 0.0332 | 3.39 | 2.69 |
| 9 | 64.0 | 0.625 | 0.210 | 0.165 | 0.0307 | 3.22 | 2.74 |
| 10 | 64.0 | 0.571 | 0.196 | 0.233 | 0.0332 | 3.16 | 2.83 |
| 11 | 64.0 | 0.629 | 0.204 | 0.167 | 0.0285 | 3.19 | 2.88 |
| 12 | 64.0 | 0.623 | 0.199 | 0.179 | 0.0260 | 3.25 | 2.92 |
| 13 | 64.0 | 0.631 | 0.200 | 0.170 | 0.0227 | 3.28 | 3.00 |
| 14 | 64.0 | 0.638 | 0.192 | 0.170 | 0.0235 | 3.28 | 3.07 |
| 15 | 64.0 | 0.604 | 0.177 | 0.219 | 0.0287 | 3.28 | 3.20 |
| 16 | 64.0 | 0.678 | 0.138 | 0.184 | 0.0407 | 3.37 | 3.37 |
| 17 | 64.0 | 0.691 | 0.113 | 0.196 | 0.0279 | 3.70 | 3.44 |
| 18 | 64.0 | 0.688 | 0.109 | 0.203 | 0.0303 | 3.65 | 3.62 |
| 19 | 64.0 | 0.681 | 0.0867 | 0.232 | 0.0420 | 3.61 | 3.80 |
| 20 | 64.0 | 0.647 | 0.0732 | 0.279 | 0.0334 | 3.76 | 3.94 |
| 21 | 64.0 | 0.632 | 0.0544 | 0.314 | 0.0312 | 3.80 | 4.06 |
| 22 | 64.0 | 0.595 | 0.0476 | 0.357 | 0.0238 | 3.98 | 4.10 |
| 23 | 64.0 | 0.621 | 0.0461 | 0.333 | 0.0230 | 4.18 | 4.16 |
| 24 | 64.0 | 0.566 | 0.0367 | 0.398 | 0.0246 | 4.18 | 4.27 |
| 25 | 64.0 | 0.575 | 0.0393 | 0.386 | 0.0308 | 4.25 | 4.48 |
| 26 | 64.0 | 0.577 | 0.0356 | 0.387 | 0.0445 | 4.05 | 4.67 |
| 27 | 64.0 | 0.430 | 0.0140 | 0.556 | 0.0529 | 2.94 | 4.48 |

## h. Anomalies

- none flagged
