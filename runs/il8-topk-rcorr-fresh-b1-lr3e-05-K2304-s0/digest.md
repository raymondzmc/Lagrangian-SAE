# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K2304-s0

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K2304-s0
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.21% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.668 against train_kl_window_mean 0.727 over the last 10% of steps (-8.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.731 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.672 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.672 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 460: output_share_from_bypass at 90% of its final value
- step 460: spike: one training batch at 3.74 nats against a mean of 1.22 before it
- step 900: spike: one training batch at 4.11 nats against a mean of 1.38 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 2.66 nats against a mean of 0.835 before it
- step 4250: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: best validation_kl on the probe batch: 0.651 nats
- step 5000: kept set never stops changing (final rate 0.414 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.91 | - | 2300 | 1.00 | 0 | 0 |
| 10 | 5.35 | 5.59 | 2300 | 1.00 | 0.171 | 0.00374 |
| 20 | 3.23 | 4.34 | 2300 | 1.00 | 0.476 | 0.00885 |
| 40 | 1.35 | 1.55 | 2300 | 1.00 | 1.19 | 0.0162 |
| 60 | 1.15 | 1.25 | 2300 | 1.00 | 1.79 | 0.0202 |
| 120 | 1.31 | 1.39 | 2300 | 1.00 | 4.62 | 0.0320 |
| 220 | 1.30 | 1.48 | 2300 | 1.00 | 7.57 | 0.0362 |
| 420 | 0.942 | 1.10 | 2300 | 1.00 | 10.7 | 0.0406 |
| 800 | 1.32 | 1.19 | 2300 | 1.00 | 15.4 | 0.0554 |
| 1450 | 0.932 | 1.04 | 2300 | 1.00 | 20.5 | 0.0596 |
| 2700 | 0.733 | 0.807 | 2300 | 1.00 | 24.3 | 0.0574 |
| 5000 | 0.672 | 0.737 | 2300 | 1.00 | 25.6 | 0.0580 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.316 | 0.426 | 0.258 | 0.165 | 2.31 | 2.37 |
| 1 | 64.0 | 0.265 | 0.556 | 0.179 | 0.0437 | 2.45 | 2.24 |
| 2 | 64.0 | 0.412 | 0.438 | 0.150 | 0.0683 | 2.72 | 2.38 |
| 3 | 64.0 | 0.490 | 0.360 | 0.150 | 0.0289 | 3.16 | 2.98 |
| 4 | 64.0 | 0.417 | 0.276 | 0.307 | 0.0353 | 3.66 | 3.44 |
| 5 | 64.0 | 0.488 | 0.223 | 0.289 | 0.0388 | 4.03 | 3.62 |
| 6 | 64.0 | 0.538 | 0.217 | 0.246 | 0.0607 | 4.15 | 3.67 |
| 7 | 64.0 | 0.587 | 0.244 | 0.169 | 0.0388 | 4.24 | 3.77 |
| 8 | 64.0 | 0.629 | 0.231 | 0.140 | 0.0434 | 4.19 | 3.77 |
| 9 | 64.0 | 0.624 | 0.222 | 0.154 | 0.0412 | 4.07 | 3.76 |
| 10 | 64.0 | 0.619 | 0.218 | 0.163 | 0.0378 | 4.20 | 3.70 |
| 11 | 64.0 | 0.612 | 0.221 | 0.167 | 0.0387 | 4.19 | 3.70 |
| 12 | 64.0 | 0.620 | 0.205 | 0.175 | 0.0365 | 4.23 | 3.70 |
| 13 | 64.0 | 0.638 | 0.217 | 0.145 | 0.0309 | 4.24 | 3.69 |
| 14 | 64.0 | 0.635 | 0.220 | 0.145 | 0.0319 | 4.30 | 3.69 |
| 15 | 64.0 | 0.659 | 0.223 | 0.119 | 0.0290 | 4.32 | 3.69 |
| 16 | 64.0 | 0.603 | 0.202 | 0.195 | 0.0258 | 4.22 | 3.73 |
| 17 | 64.0 | 0.631 | 0.220 | 0.149 | 0.0232 | 4.29 | 3.78 |
| 18 | 64.0 | 0.664 | 0.222 | 0.114 | 0.0243 | 4.21 | 3.80 |
| 19 | 64.0 | 0.627 | 0.185 | 0.188 | 0.0208 | 4.21 | 3.81 |
| 20 | 64.0 | 0.690 | 0.183 | 0.127 | 0.0202 | 4.47 | 3.83 |
| 21 | 64.0 | 0.740 | 0.174 | 0.0857 | 0.0202 | 4.42 | 3.88 |
| 22 | 64.0 | 0.735 | 0.132 | 0.133 | 0.0275 | 4.62 | 4.02 |
| 23 | 64.0 | 0.717 | 0.101 | 0.181 | 0.0270 | 4.70 | 4.09 |
| 24 | 64.0 | 0.682 | 0.0804 | 0.238 | 0.0219 | 4.72 | 4.18 |
| 25 | 64.0 | 0.735 | 0.0768 | 0.188 | 0.0194 | 4.79 | 4.25 |
| 26 | 64.0 | 0.716 | 0.0683 | 0.216 | 0.0176 | 4.84 | 4.30 |
| 27 | 64.0 | 0.723 | 0.0630 | 0.214 | 0.0201 | 4.87 | 4.37 |
| 28 | 64.0 | 0.704 | 0.0517 | 0.244 | 0.0209 | 4.87 | 4.43 |
| 29 | 64.0 | 0.666 | 0.0433 | 0.290 | 0.0190 | 4.89 | 4.48 |
| 30 | 64.0 | 0.621 | 0.0363 | 0.343 | 0.0201 | 4.91 | 4.54 |
| 31 | 64.0 | 0.619 | 0.0330 | 0.348 | 0.0312 | 4.85 | 4.59 |
| 32 | 64.0 | 0.660 | 0.0333 | 0.307 | 0.0286 | 4.96 | 4.69 |
| 33 | 64.0 | 0.590 | 0.0269 | 0.383 | 0.0282 | 4.71 | 4.73 |
| 34 | 64.0 | 0.334 | 0.0157 | 0.650 | 0.0604 | 4.40 | 4.69 |
| 35 | 64.0 | 0.606 | 0.00638 | 0.388 | 0.0738 | 3.10 | 4.51 |

## h. Anomalies

- layer 0 alone costs 0.165 nats, 5.67 times the median layer
- the probe took 2580 of 25200 seconds, over the 10% allowed
- layers whose output is more than half bypass: [1]
