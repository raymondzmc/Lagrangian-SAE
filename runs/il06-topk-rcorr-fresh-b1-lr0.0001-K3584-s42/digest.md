# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 128 neurons a layer (K = 3,584, 4.17% of a layer) in place of 64; the correction at 0.0001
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
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.85% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.320 against train_kl_window_mean 0.332 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.334 | 0.334 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.318 | 0.318 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.318 | 0.318 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 360: spike: one training batch at 1.25 nats against a mean of 0.523 before it
- step 700: spike: one training batch at 1.33 nats against a mean of 0.494 before it
- step 1600: spike: one training batch at 1.03 nats against a mean of 0.449 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.312 nats
- step 5000: kept set never stops changing (final rate 0.196 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.83 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.30 | 1.26 | 3580 | 1.00 | 0.166 | 0.00337 |
| 20 | 0.871 | 1.03 | 3580 | 1.00 | 0.398 | 0.00754 |
| 40 | 0.675 | 0.724 | 3580 | 1.00 | 0.835 | 0.0130 |
| 60 | 0.598 | 0.627 | 3580 | 1.00 | 1.24 | 0.0157 |
| 120 | 0.545 | 0.560 | 3580 | 1.00 | 2.79 | 0.0222 |
| 220 | 0.516 | 0.519 | 3580 | 1.00 | 4.64 | 0.0284 |
| 420 | 0.486 | 0.506 | 3580 | 1.00 | 7.26 | 0.0360 |
| 800 | 0.487 | 0.535 | 3580 | 1.00 | 10.7 | 0.0454 |
| 1450 | 0.458 | 0.487 | 3580 | 1.00 | 14.2 | 0.0538 |
| 2700 | 0.387 | 0.405 | 3580 | 1.00 | 17.2 | 0.0613 |
| 5000 | 0.318 | 0.333 | 3580 | 1.00 | 18.0 | 0.0635 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.471 | 0.340 | 0.188 | 0.0905 | 2.88 | 2.28 |
| 1 | 128 | 0.452 | 0.300 | 0.248 | 0.0739 | 3.20 | 2.53 |
| 2 | 128 | 0.483 | 0.294 | 0.223 | 0.0747 | 3.31 | 2.64 |
| 3 | 128 | 0.552 | 0.255 | 0.193 | 0.0630 | 3.34 | 2.74 |
| 4 | 128 | 0.608 | 0.255 | 0.137 | 0.0574 | 3.31 | 2.80 |
| 5 | 128 | 0.611 | 0.254 | 0.135 | 0.0565 | 3.32 | 2.76 |
| 6 | 128 | 0.657 | 0.246 | 0.0970 | 0.0467 | 3.46 | 2.84 |
| 7 | 128 | 0.649 | 0.231 | 0.120 | 0.0355 | 3.43 | 2.87 |
| 8 | 128 | 0.653 | 0.228 | 0.119 | 0.0313 | 3.49 | 2.86 |
| 9 | 128 | 0.643 | 0.209 | 0.148 | 0.0269 | 3.35 | 2.88 |
| 10 | 128 | 0.597 | 0.192 | 0.211 | 0.0298 | 3.26 | 2.93 |
| 11 | 128 | 0.657 | 0.194 | 0.149 | 0.0239 | 3.35 | 2.95 |
| 12 | 128 | 0.653 | 0.188 | 0.159 | 0.0217 | 3.36 | 2.97 |
| 13 | 128 | 0.662 | 0.189 | 0.149 | 0.0185 | 3.39 | 3.03 |
| 14 | 128 | 0.671 | 0.177 | 0.152 | 0.0198 | 3.39 | 3.09 |
| 15 | 128 | 0.637 | 0.162 | 0.201 | 0.0251 | 3.38 | 3.19 |
| 16 | 128 | 0.713 | 0.125 | 0.162 | 0.0310 | 3.30 | 3.35 |
| 17 | 128 | 0.713 | 0.105 | 0.182 | 0.0215 | 3.53 | 3.40 |
| 18 | 128 | 0.718 | 0.0977 | 0.184 | 0.0220 | 3.52 | 3.48 |
| 19 | 128 | 0.717 | 0.0768 | 0.207 | 0.0279 | 3.42 | 3.62 |
| 20 | 128 | 0.687 | 0.0634 | 0.250 | 0.0209 | 3.44 | 3.67 |
| 21 | 128 | 0.669 | 0.0458 | 0.285 | 0.0186 | 3.41 | 3.71 |
| 22 | 128 | 0.633 | 0.0406 | 0.327 | 0.0136 | 3.52 | 3.66 |
| 23 | 128 | 0.652 | 0.0381 | 0.310 | 0.0133 | 3.69 | 3.67 |
| 24 | 128 | 0.598 | 0.0303 | 0.372 | 0.0142 | 3.72 | 3.74 |
| 25 | 128 | 0.613 | 0.0320 | 0.355 | 0.0187 | 3.77 | 3.89 |
| 26 | 128 | 0.620 | 0.0294 | 0.350 | 0.0286 | 3.60 | 4.02 |
| 27 | 128 | 0.434 | 0.0126 | 0.554 | 0.0374 | 2.75 | 3.81 |

## h. Anomalies

- none flagged
