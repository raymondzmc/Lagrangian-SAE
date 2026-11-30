# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s0

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s0
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: top-k with the correction, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.288 against train_kl_window_mean 0.292 over the last 10% of steps (-1.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.292 | 0.292 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.284 | 0.284 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.284 | 0.284 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1700: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 2300: spike: one training batch at 0.724 nats against a mean of 0.332 before it
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: spike: one training batch at 0.988 nats against a mean of 0.292 before it
- step 4550: best validation_kl on the probe batch: 0.280 nats
- step 5000: kept set never stops changing (final rate 0.210 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.15 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.851 | 1.21 | 7170 | 1.00 | 0.0894 | 0.000487 |
| 20 | 0.780 | 0.911 | 7170 | 1.00 | 0.246 | 0.00126 |
| 40 | 0.589 | 0.641 | 7170 | 1.00 | 0.548 | 0.00233 |
| 60 | 0.521 | 0.532 | 7170 | 1.00 | 0.817 | 0.00320 |
| 120 | 0.435 | 0.468 | 7170 | 1.00 | 1.65 | 0.00465 |
| 220 | 0.410 | 0.433 | 7170 | 1.00 | 2.76 | 0.00593 |
| 420 | 0.370 | 0.383 | 7170 | 1.00 | 4.27 | 0.00732 |
| 800 | 0.352 | 0.374 | 7170 | 1.00 | 6.27 | 0.00883 |
| 1450 | 0.329 | 0.359 | 7170 | 1.00 | 8.59 | 0.0104 |
| 2700 | 0.304 | 0.318 | 7170 | 1.00 | 10.7 | 0.0118 |
| 5000 | 0.284 | 0.292 | 7170 | 1.00 | 11.2 | 0.0121 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.628 | 0.130 | 0.242 | 0.0358 | 1.21 | 1.12 |
| 1 | 256 | 0.495 | 0.136 | 0.369 | 0.0326 | 1.76 | 1.64 |
| 2 | 256 | 0.617 | 0.148 | 0.234 | 0.0423 | 2.07 | 1.78 |
| 3 | 256 | 0.552 | 0.110 | 0.337 | 0.0461 | 2.07 | 1.82 |
| 4 | 256 | 0.668 | 0.123 | 0.209 | 0.0408 | 2.06 | 1.82 |
| 5 | 256 | 0.725 | 0.117 | 0.158 | 0.0434 | 2.01 | 1.83 |
| 6 | 256 | 0.752 | 0.115 | 0.133 | 0.0376 | 2.09 | 1.87 |
| 7 | 256 | 0.735 | 0.114 | 0.151 | 0.0302 | 2.10 | 1.91 |
| 8 | 256 | 0.754 | 0.108 | 0.139 | 0.0261 | 2.13 | 1.93 |
| 9 | 256 | 0.717 | 0.0933 | 0.190 | 0.0243 | 2.09 | 1.96 |
| 10 | 256 | 0.643 | 0.0685 | 0.288 | 0.0215 | 2.10 | 1.98 |
| 11 | 256 | 0.754 | 0.0744 | 0.171 | 0.0173 | 2.11 | 1.99 |
| 12 | 256 | 0.778 | 0.0765 | 0.145 | 0.0178 | 2.14 | 2.01 |
| 13 | 256 | 0.782 | 0.0735 | 0.145 | 0.0126 | 2.17 | 2.02 |
| 14 | 256 | 0.805 | 0.0652 | 0.130 | 0.0119 | 2.14 | 2.06 |
| 15 | 256 | 0.766 | 0.0598 | 0.174 | 0.0128 | 2.17 | 2.12 |
| 16 | 256 | 0.828 | 0.0363 | 0.135 | 0.0164 | 2.20 | 2.16 |
| 17 | 256 | 0.766 | 0.0279 | 0.206 | 0.00888 | 2.23 | 2.14 |
| 18 | 256 | 0.777 | 0.0232 | 0.200 | 0.00961 | 2.21 | 2.15 |
| 19 | 256 | 0.786 | 0.0155 | 0.198 | 0.0103 | 2.20 | 2.16 |
| 20 | 256 | 0.729 | 0.0116 | 0.260 | 0.00700 | 2.23 | 2.22 |
| 21 | 256 | 0.729 | 0.00850 | 0.262 | 0.00530 | 2.25 | 2.21 |
| 22 | 256 | 0.690 | 0.00695 | 0.303 | 0.00428 | 2.27 | 2.23 |
| 23 | 256 | 0.693 | 0.00645 | 0.300 | 0.00430 | 2.32 | 2.23 |
| 24 | 256 | 0.617 | 0.00447 | 0.378 | 0.00578 | 2.29 | 2.23 |
| 25 | 256 | 0.627 | 0.00379 | 0.369 | 0.0107 | 2.31 | 2.25 |
| 26 | 256 | 0.516 | 0.00308 | 0.481 | 0.0139 | 2.21 | 2.25 |
| 27 | 256 | 0.418 | 0.000971 | 0.581 | 0.0126 | 1.66 | 2.14 |

## h. Anomalies

- none flagged
