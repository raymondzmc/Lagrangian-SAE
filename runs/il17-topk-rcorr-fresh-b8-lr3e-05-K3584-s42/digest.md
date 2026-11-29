# Digest: il17-topk-rcorr-fresh-b8-lr3e-05-K3584-s42

## a. Header

- run: il17-topk-rcorr-fresh-b8-lr3e-05-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 40000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 160,000 contexts in place of 20,000, every context read once
- config diff from the parent:
  - optim.train_contexts: 20000 -> 160000

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the correction at 160,000 contexts at 128 a layer on Qwen3-1.7B: the matched-token baseline. Seed 42.

**Predictions**

- far below its 20,000-context value (0.4049)
- still improving at the end

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 76 of 839 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.89% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.298 against train_kl_window_mean 0.315 over the last 10% of steps (-5.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.312 | 0.312 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.290 | 0.290 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.290 | 0.290 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 40000 | 40000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 7400: spike: one training batch at 2.39 nats against a mean of 0.454 before it
- step 7500: spike: one training batch at 2.16 nats against a mean of 0.442 before it
- step 14950: output_share_from_bypass at 90% of its final value
- step 16250: re-mixing matrix at 90% of its final change
- step 17500: spike: one training batch at 2.23 nats against a mean of 0.401 before it
- step 17700: bypass matrix at 90% of its final norm
- step 30250: correction_update_to_weight_ratio under 1e-4 from here on
- step 38500: best validation_kl on the probe batch: 0.285 nats
- step 40000: kept set never stops changing (final rate 0.188 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.41 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.00 | 2.61 | 3580 | 1.00 | 0.0823 | 0.000466 |
| 20 | 1.62 | 2.08 | 3580 | 1.00 | 0.234 | 0.00130 |
| 50 | 0.954 | 1.07 | 3580 | 1.00 | 0.637 | 0.00316 |
| 120 | 0.663 | 0.707 | 3580 | 1.00 | 1.38 | 0.00511 |
| 280 | 0.569 | 0.597 | 3580 | 1.00 | 2.55 | 0.00679 |
| 650 | 0.505 | 0.526 | 3580 | 1.00 | 4.37 | 0.00860 |
| 1450 | 0.455 | 0.486 | 3580 | 1.00 | 7.30 | 0.0106 |
| 3300 | 0.446 | 0.453 | 3580 | 1.00 | 12.5 | 0.0140 |
| 7600 | 0.441 | 0.437 | 3580 | 1.00 | 21.5 | 0.0201 |
| 17450 | 0.362 | 0.401 | 3580 | 1.00 | 30.4 | 0.0256 |
| 40000 | 0.290 | 0.324 | 3580 | 1.00 | 33.2 | 0.0278 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.471 | 0.332 | 0.197 | 0.0912 | 5.33 | 4.80 |
| 1 | 128 | 0.421 | 0.280 | 0.299 | 0.0541 | 5.68 | 4.98 |
| 2 | 128 | 0.533 | 0.280 | 0.186 | 0.0556 | 6.07 | 5.09 |
| 3 | 128 | 0.510 | 0.226 | 0.264 | 0.0602 | 6.10 | 5.35 |
| 4 | 128 | 0.593 | 0.252 | 0.155 | 0.0535 | 6.04 | 5.57 |
| 5 | 128 | 0.645 | 0.229 | 0.126 | 0.0497 | 6.14 | 5.57 |
| 6 | 128 | 0.669 | 0.221 | 0.110 | 0.0493 | 6.37 | 5.77 |
| 7 | 128 | 0.665 | 0.208 | 0.127 | 0.0381 | 6.41 | 5.88 |
| 8 | 128 | 0.681 | 0.201 | 0.117 | 0.0339 | 6.56 | 5.93 |
| 9 | 128 | 0.667 | 0.170 | 0.163 | 0.0340 | 6.37 | 6.04 |
| 10 | 128 | 0.610 | 0.136 | 0.254 | 0.0320 | 6.34 | 6.08 |
| 11 | 128 | 0.693 | 0.148 | 0.159 | 0.0271 | 6.45 | 6.13 |
| 12 | 128 | 0.715 | 0.147 | 0.138 | 0.0260 | 6.57 | 6.23 |
| 13 | 128 | 0.716 | 0.146 | 0.138 | 0.0196 | 6.66 | 6.34 |
| 14 | 128 | 0.736 | 0.133 | 0.131 | 0.0198 | 6.55 | 6.48 |
| 15 | 128 | 0.715 | 0.113 | 0.172 | 0.0215 | 6.59 | 6.71 |
| 16 | 128 | 0.775 | 0.0747 | 0.150 | 0.0289 | 6.22 | 6.96 |
| 17 | 128 | 0.750 | 0.0600 | 0.190 | 0.0169 | 6.47 | 6.92 |
| 18 | 128 | 0.757 | 0.0540 | 0.189 | 0.0172 | 6.35 | 7.01 |
| 19 | 128 | 0.777 | 0.0379 | 0.185 | 0.0226 | 6.17 | 7.03 |
| 20 | 128 | 0.723 | 0.0292 | 0.247 | 0.0171 | 6.19 | 7.15 |
| 21 | 128 | 0.733 | 0.0231 | 0.244 | 0.0136 | 6.31 | 7.03 |
| 22 | 128 | 0.694 | 0.0194 | 0.286 | 0.0127 | 6.32 | 6.99 |
| 23 | 128 | 0.695 | 0.0184 | 0.287 | 0.0110 | 6.49 | 6.98 |
| 24 | 128 | 0.613 | 0.0133 | 0.373 | 0.0130 | 6.47 | 7.07 |
| 25 | 128 | 0.607 | 0.0119 | 0.381 | 0.0213 | 6.54 | 7.28 |
| 26 | 128 | 0.473 | 0.0107 | 0.516 | 0.0338 | 6.24 | 7.49 |
| 27 | 128 | 0.381 | 0.00419 | 0.615 | 0.105 | 5.15 | 7.35 |

## h. Anomalies

- none flagged
