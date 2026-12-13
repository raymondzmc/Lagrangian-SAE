# Digest: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42

## a. Header

- run: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42
- parent: none
- git commit: 98a5a77b6b
- model: Qwen/Qwen3-14B; K = 2560 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42**

The tracked cut-off baseline on Qwen3-14B, 64 a layer, seed 42, 20,000 contexts, the correction at 2e-5, every update's gradient norm
clipped at 10 (every arm on this model takes both; see the method's hypothesis and the plan for why). A comparator of
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K2560-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Fit: peak memory under 78 GB on an 80 GB card.
3. Order: the tracked cut-off below top-k on test KL at exactly K, by 4% to 9% (4.5% to 8.1% on Qwen3-8B, every seed).
   No prediction of either's KL: nothing has finished on this model.

## c. Health flags

- reached the count: no (active_count 2600 against K 2560, +1.6%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.75% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.568 against train_kl_window_mean 0.709 over the last 10% of steps (-19.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.697 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.559 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.571 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2600 | - | - | - |
| trained numbers (count) | 2097356800 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1450: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 2.99 nats against a mean of 0.895 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2150: spike: one training batch at 2.94 nats against a mean of 0.886 before it
- step 2550: spike: one training batch at 2.16 nats against a mean of 0.793 before it
- step 4800: best validation_kl on the probe batch: 0.554 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.302 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.37 | - | 2070 | 0.599 | 0 | 0 |
| 10 | 3.93 | 5.00 | 3960 | 0.553 | 0.181 | 0.00336 |
| 20 | 1.71 | 3.24 | 2900 | 0.681 | 0.519 | 0.00898 |
| 40 | 1.09 | 1.38 | 2560 | 0.727 | 1.25 | 0.0154 |
| 60 | 0.951 | 1.25 | 2510 | 0.712 | 2.03 | 0.0188 |
| 120 | 0.844 | 1.09 | 2590 | 0.715 | 4.64 | 0.0265 |
| 220 | 0.769 | 1.05 | 2680 | 0.716 | 7.62 | 0.0316 |
| 420 | 0.785 | 0.962 | 2590 | 0.705 | 10.9 | 0.0359 |
| 800 | 0.765 | 0.951 | 2610 | 0.703 | 15.3 | 0.0415 |
| 1450 | 0.746 | 0.904 | 2600 | 0.697 | 19.9 | 0.0461 |
| 2700 | 0.684 | 0.818 | 2570 | 0.685 | 24.2 | 0.0503 |
| 5000 | 0.571 | 0.699 | 2600 | 0.660 | 25.3 | 0.0510 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 62.2 | 0.337 | 0.343 | 0.320 | 0.0234 | 3.86 | 3.82 |
| 1 | 61.0 | 0.424 | 0.336 | 0.240 | 0.0122 | 4.03 | 3.47 |
| 2 | 65.4 | 0.483 | 0.355 | 0.162 | 0.00791 | 3.94 | 3.38 |
| 3 | 63.1 | 0.512 | 0.321 | 0.167 | 0.00651 | 4.09 | 3.34 |
| 4 | 65.3 | 0.478 | 0.268 | 0.254 | 0.00871 | 3.96 | 3.35 |
| 5 | 69.6 | 0.590 | 0.251 | 0.159 | 0.00713 | 3.99 | 3.39 |
| 6 | 66.1 | 0.515 | 0.262 | 0.224 | 0.0147 | 3.78 | 3.37 |
| 7 | 67.9 | 0.483 | 0.252 | 0.265 | 0.0112 | 3.88 | 3.40 |
| 8 | 69.8 | 0.547 | 0.212 | 0.241 | 0.0150 | 3.90 | 3.43 |
| 9 | 67.5 | 0.606 | 0.169 | 0.224 | 0.0161 | 3.86 | 3.43 |
| 10 | 68.4 | 0.671 | 0.199 | 0.130 | 0.0156 | 3.86 | 3.47 |
| 11 | 66.3 | 0.645 | 0.184 | 0.171 | 0.0164 | 3.86 | 3.49 |
| 12 | 67.5 | 0.646 | 0.180 | 0.174 | 0.0182 | 3.91 | 3.49 |
| 13 | 66.6 | 0.635 | 0.173 | 0.192 | 0.0167 | 3.87 | 3.50 |
| 14 | 65.0 | 0.627 | 0.170 | 0.202 | 0.0184 | 3.87 | 3.50 |
| 15 | 62.4 | 0.638 | 0.178 | 0.184 | 0.0224 | 3.93 | 3.50 |
| 16 | 59.8 | 0.606 | 0.186 | 0.208 | 0.0188 | 3.93 | 3.50 |
| 17 | 62.8 | 0.610 | 0.192 | 0.198 | 0.0193 | 3.99 | 3.51 |
| 18 | 60.6 | 0.634 | 0.188 | 0.178 | 0.0204 | 3.87 | 3.52 |
| 19 | 60.9 | 0.686 | 0.203 | 0.110 | 0.0186 | 3.99 | 3.53 |
| 20 | 62.1 | 0.653 | 0.180 | 0.167 | 0.0187 | 3.90 | 3.54 |
| 21 | 66.6 | 0.682 | 0.164 | 0.154 | 0.0198 | 3.97 | 3.57 |
| 22 | 68.7 | 0.713 | 0.153 | 0.134 | 0.0170 | 4.03 | 3.59 |
| 23 | 67.9 | 0.762 | 0.146 | 0.0915 | 0.0178 | 4.04 | 3.63 |
| 24 | 69.0 | 0.776 | 0.128 | 0.0962 | 0.0207 | 4.08 | 3.68 |
| 25 | 69.2 | 0.746 | 0.107 | 0.148 | 0.0227 | 4.06 | 3.72 |
| 26 | 67.3 | 0.737 | 0.0950 | 0.168 | 0.0233 | 4.09 | 3.79 |
| 27 | 67.6 | 0.759 | 0.0783 | 0.163 | 0.0233 | 4.09 | 3.84 |
| 28 | 66.4 | 0.756 | 0.0671 | 0.177 | 0.0184 | 4.13 | 3.90 |
| 29 | 66.8 | 0.761 | 0.0635 | 0.176 | 0.0234 | 4.17 | 3.96 |
| 30 | 66.3 | 0.712 | 0.0531 | 0.235 | 0.0193 | 4.20 | 4.00 |
| 31 | 66.2 | 0.700 | 0.0506 | 0.249 | 0.0188 | 4.21 | 4.04 |
| 32 | 66.3 | 0.665 | 0.0430 | 0.292 | 0.0182 | 4.25 | 4.06 |
| 33 | 64.7 | 0.659 | 0.0375 | 0.303 | 0.0170 | 4.29 | 4.09 |
| 34 | 63.6 | 0.671 | 0.0368 | 0.292 | 0.0138 | 4.32 | 4.12 |
| 35 | 60.7 | 0.595 | 0.0304 | 0.374 | 0.0251 | 4.25 | 4.15 |
| 36 | 58.8 | 0.633 | 0.0315 | 0.336 | 0.0164 | 4.36 | 4.19 |
| 37 | 58.7 | 0.564 | 0.0234 | 0.412 | 0.0240 | 4.20 | 4.22 |
| 38 | 60.4 | 0.423 | 0.0123 | 0.565 | 0.0514 | 3.82 | 4.21 |
| 39 | 65.0 | 0.626 | 0.00538 | 0.369 | 0.168 | 2.83 | 4.01 |

## h. Anomalies

- layer 39 alone costs 0.168 nats, 9.10 times the median layer
- the probe took 3160 of 14300 seconds, over the 10% allowed
