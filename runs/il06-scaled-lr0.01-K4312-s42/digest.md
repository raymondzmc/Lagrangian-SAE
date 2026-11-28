# Digest: il06-scaled-lr0.01-K4312-s42

## a. Header

- run: il06-scaled-lr0.01-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: each layer's top-k ranks by magnitude times a trained scale per neuron (its log trained at rate 0.01 from 0, with the correction); still exactly 154 a layer at every token
- config diff from the parent:
  - optim.lr: 0.0001 -> 0.01
  - trainable.correction_lr: None -> 0.0001
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.kind: topk_layer -> topk_scaled
  - trainable.mask.score: magnitude -> (absent)
  - trainable.mask.seed: 0 -> (absent)
  - trainable.train: correction -> both

## b. Hypothesis and predictions

**Hypothesis**

F: under the correction the best selection is near magnitude ranking, so start there and learn the departures. At step 0 this run is the baseline.

**Predictions**

- validation_kl at step 0 equals the baseline's (1.64) and kept_overlap_with_topk is 1.00 at step 0
- F true: validation KL at exactly K below the joint arm's 0.297 and at least 5% below the baseline's 0.309; kept_share_inside_own_count_topk stays above 0.9 (a small departure that pays)
- F false, nothing to learn: within 2% of the baseline with selection_movement_from_start under 0.05
- F false, noise: above the baseline, with kept_overlap_with_topk falling steadily (the scales random-walk away from a good start); expected first at the highest rate
- selection_gradient_half_batch_sign_agreement near 0.50, as for thresholds

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.95% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.329 against train_kl_window_mean 0.342 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.339 | 0.309 [+9.6%] | 0.611 [-44.5%] | 0.297 [+14.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.331 | 0.294 [+12.4%] | 0.590 [-43.9%] | 0.289 [+14.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.331 | 0.294 [+12.4%] | 0.600 [-44.8%] | 0.289 [+14.4%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 460: spike: one training batch at 1.94 nats against a mean of 0.510 before it
- step 1000: spike: one training batch at 1.50 nats against a mean of 0.445 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 1.23 nats against a mean of 0.400 before it
- step 3550: selection numbers at 90% of their final movement
- step 4750: best validation_kl on the probe batch: 0.325 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.190 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 1.64 | - | 4310 | 0 | 1.00 | 0 | 0 |
| 10 | 0.947 | 1.14 | 4310 | 0.00172 | 0.996 | 0.152 | 0.00308 |
| 20 | 0.747 | 0.845 | 4310 | 0.00449 | 0.990 | 0.371 | 0.00679 |
| 40 | 0.585 | 0.640 | 4310 | 0.0110 | 0.979 | 0.791 | 0.0119 |
| 60 | 0.520 | 0.589 | 4310 | 0.0185 | 0.967 | 1.21 | 0.0147 |
| 120 | 0.482 | 0.505 | 4310 | 0.0489 | 0.925 | 2.76 | 0.0212 |
| 220 | 0.473 | 0.488 | 4310 | 0.0901 | 0.876 | 4.66 | 0.0272 |
| 420 | 0.513 | 0.495 | 4310 | 0.163 | 0.803 | 8.52 | 0.0397 |
| 800 | 0.430 | 0.453 | 4310 | 0.262 | 0.749 | 11.1 | 0.0447 |
| 1450 | 0.438 | 0.449 | 4310 | 0.423 | 0.692 | 13.9 | 0.0526 |
| 2700 | 0.393 | 0.411 | 4310 | 0.667 | 0.643 | 16.6 | 0.0593 |
| 5000 | 0.331 | 0.351 | 4310 | 0.858 | 0.617 | 17.4 | 0.0613 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.468 | 0.342 | 0.190 | 0.101 | 0.516 | 2.85 | 2.28 |
| 1 | 154 | 0.451 | 0.295 | 0.254 | 0.0951 | 0.423 | 3.13 | 2.46 |
| 2 | 154 | 0.599 | 0.236 | 0.165 | 0.0766 | 0.505 | 3.17 | 2.64 |
| 3 | 154 | 0.555 | 0.248 | 0.197 | 0.0679 | 0.511 | 3.24 | 2.73 |
| 4 | 154 | 0.610 | 0.249 | 0.141 | 0.0631 | 0.570 | 3.20 | 2.78 |
| 5 | 154 | 0.615 | 0.247 | 0.138 | 0.0597 | 0.607 | 3.23 | 2.77 |
| 6 | 154 | 0.668 | 0.235 | 0.0975 | 0.0484 | 0.611 | 3.38 | 2.84 |
| 7 | 154 | 0.657 | 0.223 | 0.120 | 0.0353 | 0.604 | 3.35 | 2.86 |
| 8 | 154 | 0.659 | 0.220 | 0.121 | 0.0313 | 0.561 | 3.35 | 2.85 |
| 9 | 154 | 0.648 | 0.201 | 0.151 | 0.0294 | 0.551 | 3.22 | 2.87 |
| 10 | 154 | 0.606 | 0.184 | 0.210 | 0.0307 | 0.608 | 3.15 | 2.91 |
| 11 | 154 | 0.666 | 0.187 | 0.148 | 0.0253 | 0.651 | 3.22 | 2.90 |
| 12 | 154 | 0.665 | 0.178 | 0.158 | 0.0232 | 0.713 | 3.21 | 2.91 |
| 13 | 154 | 0.669 | 0.180 | 0.151 | 0.0204 | 0.681 | 3.24 | 2.96 |
| 14 | 154 | 0.685 | 0.166 | 0.149 | 0.0211 | 0.739 | 3.21 | 3.00 |
| 15 | 154 | 0.650 | 0.155 | 0.195 | 0.0261 | 0.833 | 3.20 | 3.07 |
| 16 | 154 | 0.728 | 0.115 | 0.156 | 0.0325 | 1.13 | 2.98 | 3.15 |
| 17 | 154 | 0.718 | 0.102 | 0.181 | 0.0216 | 0.989 | 3.24 | 3.21 |
| 18 | 154 | 0.720 | 0.0950 | 0.185 | 0.0228 | 1.16 | 3.41 | 3.39 |
| 19 | 154 | 0.715 | 0.0739 | 0.211 | 0.0276 | 1.49 | 3.39 | 3.55 |
| 20 | 154 | 0.683 | 0.0613 | 0.255 | 0.0216 | 1.45 | 3.39 | 3.60 |
| 21 | 154 | 0.666 | 0.0444 | 0.290 | 0.0194 | 1.36 | 3.36 | 3.61 |
| 22 | 154 | 0.626 | 0.0392 | 0.335 | 0.0141 | 1.01 | 3.49 | 3.58 |
| 23 | 154 | 0.645 | 0.0369 | 0.318 | 0.0136 | 0.848 | 3.63 | 3.60 |
| 24 | 154 | 0.591 | 0.0289 | 0.381 | 0.0138 | 0.929 | 3.67 | 3.65 |
| 25 | 154 | 0.616 | 0.0311 | 0.353 | 0.0188 | 1.21 | 3.73 | 3.78 |
| 26 | 154 | 0.614 | 0.0291 | 0.357 | 0.0302 | 1.68 | 3.53 | 3.92 |
| 27 | 154 | 0.413 | 0.0120 | 0.575 | 0.0357 | 1.09 | 2.75 | 3.72 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
