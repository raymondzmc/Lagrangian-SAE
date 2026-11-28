# Digest: il06-topk-rcorr-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0003-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 128 neurons a layer (K = 3,584, 4.17% of a layer) in place of 64; the correction at 0.0003
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1...

## b. Hypothesis and predictions

**Hypothesis**

Reference for the final comparison at 128 a layer: the baseline's three-value grid, as at 64. No new method.

**Predictions**

- at 1e-4 near the old-text run of wave 1 (0.336)
- 1e-4 is the best of the three, as at 64

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.89% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.404 against train_kl_window_mean 0.399 over the last 10% of steps (+1.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.402 | 0.402 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.395 | 0.395 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.395 | 0.395 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 100: spike: one training batch at 2.69 nats against a mean of 0.643 before it
- step 340: spike: one training batch at 1.78 nats against a mean of 0.799 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 3400: spike: one training batch at 1.02 nats against a mean of 0.480 before it
- step 4950: best validation_kl on the probe batch: 0.391 nats
- step 5000: kept set never stops changing (final rate 0.204 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000267)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.83 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.06 | 1.16 | 3580 | 1.00 | 0.396 | 0.00681 |
| 20 | 0.743 | 0.878 | 3580 | 1.00 | 0.922 | 0.0140 |
| 40 | 0.623 | 0.668 | 3580 | 1.00 | 1.94 | 0.0199 |
| 60 | 0.587 | 0.610 | 3580 | 1.00 | 3.01 | 0.0231 |
| 120 | 1.05 | 1.07 | 3580 | 1.00 | 11.0 | 0.0573 |
| 220 | 0.760 | 0.751 | 3580 | 1.00 | 14.7 | 0.0627 |
| 420 | 0.790 | 0.786 | 3580 | 1.00 | 22.5 | 0.0761 |
| 800 | 0.664 | 0.712 | 3580 | 1.00 | 28.0 | 0.0847 |
| 1450 | 0.599 | 0.620 | 3580 | 1.00 | 34.9 | 0.0934 |
| 2700 | 0.529 | 0.541 | 3580 | 1.00 | 42.3 | 0.104 |
| 5000 | 0.395 | 0.398 | 3580 | 1.00 | 44.1 | 0.107 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.331 | 0.536 | 0.133 | 0.202 | 8.35 | 6.18 |
| 1 | 128 | 0.390 | 0.454 | 0.156 | 0.251 | 8.31 | 5.84 |
| 2 | 128 | 0.423 | 0.429 | 0.148 | 0.235 | 8.35 | 5.87 |
| 3 | 128 | 0.495 | 0.369 | 0.136 | 0.178 | 8.26 | 6.11 |
| 4 | 128 | 0.564 | 0.333 | 0.103 | 0.196 | 8.34 | 6.33 |
| 5 | 128 | 0.544 | 0.346 | 0.109 | 0.190 | 8.51 | 6.36 |
| 6 | 128 | 0.588 | 0.333 | 0.0786 | 0.165 | 8.81 | 6.48 |
| 7 | 128 | 0.583 | 0.315 | 0.102 | 0.145 | 8.85 | 6.53 |
| 8 | 128 | 0.582 | 0.315 | 0.102 | 0.154 | 8.85 | 6.57 |
| 9 | 128 | 0.579 | 0.292 | 0.129 | 0.138 | 8.34 | 6.59 |
| 10 | 128 | 0.544 | 0.274 | 0.182 | 0.134 | 8.15 | 6.75 |
| 11 | 128 | 0.592 | 0.279 | 0.129 | 0.0896 | 8.28 | 6.82 |
| 12 | 128 | 0.591 | 0.272 | 0.137 | 0.0902 | 8.27 | 6.86 |
| 13 | 128 | 0.594 | 0.272 | 0.133 | 0.0958 | 8.31 | 6.98 |
| 14 | 128 | 0.609 | 0.258 | 0.133 | 0.101 | 8.26 | 7.08 |
| 15 | 128 | 0.582 | 0.239 | 0.179 | 0.104 | 8.10 | 7.37 |
| 16 | 128 | 0.656 | 0.193 | 0.152 | 0.0847 | 7.73 | 7.64 |
| 17 | 128 | 0.688 | 0.157 | 0.155 | 0.0603 | 7.94 | 7.76 |
| 18 | 128 | 0.693 | 0.143 | 0.163 | 0.0389 | 8.25 | 8.05 |
| 19 | 128 | 0.699 | 0.120 | 0.181 | 0.0467 | 8.12 | 8.42 |
| 20 | 128 | 0.679 | 0.102 | 0.218 | 0.0350 | 8.12 | 8.65 |
| 21 | 128 | 0.667 | 0.0751 | 0.258 | 0.0355 | 8.14 | 8.75 |
| 22 | 128 | 0.631 | 0.0698 | 0.299 | 0.0285 | 8.44 | 8.63 |
| 23 | 128 | 0.637 | 0.0693 | 0.294 | 0.0258 | 8.80 | 8.70 |
| 24 | 128 | 0.585 | 0.0593 | 0.355 | 0.0276 | 8.87 | 8.96 |
| 25 | 128 | 0.598 | 0.0643 | 0.338 | 0.0311 | 8.99 | 9.42 |
| 26 | 128 | 0.576 | 0.0624 | 0.361 | 0.0660 | 8.48 | 9.84 |
| 27 | 128 | 0.395 | 0.0336 | 0.572 | 0.272 | 7.07 | 9.43 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
