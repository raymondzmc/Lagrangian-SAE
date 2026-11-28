# Digest: il06-joint-fresh-b4-lr0.0001-K1792-s42

## a. Header

- run: il06-joint-fresh-b4-lr0.0001-K1792-s42
- parent: il06-joint-fresh-b2-lr0.0001-K1792-s42
- git commit: b12478d89a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 4 times 40,000 contexts, each read once; the correction at 0.0001
- config diff from the parent:
  - optim.train_contexts: 80000 -> 160000
  - trainable.mask.average_from_step: 9500 -> 19000

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: yes (active_count 1794 against K 1792, +0.1%)
- NaN or spike: yes (0 non-finite values, 22 of 439 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.63% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.312 against train_kl_window_mean 0.315 over the last 10% of steps (-0.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.312 | 0.351 [-11.0%] | 0.989 [-68.4%] | 0.379 [-17.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.307 | 0.343 [-10.6%] | 0.961 [-68.1%] | 0.363 [-15.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.307 | 0.343 [-10.5%] | 0.957 [-67.9%] | 0.362 [-15.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1794 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 20000 | 20000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 2.23 nats against a mean of 0.674 before it
- step 5700: selection numbers at 90% of their final movement
- step 6350: spike: one training batch at 1.62 nats against a mean of 0.477 before it
- step 8300: output_share_from_bypass at 90% of its final value
- step 8700: re-mixing matrix at 90% of its final change
- step 9200: bypass matrix at 90% of its final norm
- step 14700: spike: one training batch at 1.14 nats against a mean of 0.352 before it
- step 18950: active_count within 1% of K from here on
- step 19900: correction_update_to_weight_ratio under 1e-4 from here on
- step 20000: best validation_kl on the probe batch: 0.307 nats
- step 20000: multiplier within 1% of its final value (0.121) from here on
- step 20000: kept set never stops changing (final rate 0.180 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 3.77 | 3.80 | 5030 | 1.91 | 0.00526 | 0.174 | 0.167 | 0.00412 |
| 20 | 2.12 | 2.41 | 4140 | 3.24 | 0.0207 | 0.201 | 0.397 | 0.00904 |
| 50 | 1.04 | 1.10 | 2600 | 5.10 | 0.158 | 0.280 | 1.02 | 0.0183 |
| 100 | 0.974 | 0.997 | 1680 | 4.99 | 0.398 | 0.323 | 2.10 | 0.0270 |
| 210 | 0.749 | 0.769 | 1640 | 4.34 | 0.468 | 0.347 | 3.94 | 0.0325 |
| 450 | 0.634 | 0.649 | 1740 | 3.05 | 0.585 | 0.375 | 6.64 | 0.0383 |
| 950 | 0.569 | 0.585 | 1740 | 0.922 | 0.763 | 0.397 | 9.84 | 0.0470 |
| 2050 | 0.500 | 0.519 | 1790 | 0.246 | 0.993 | 0.403 | 15.0 | 0.0605 |
| 4350 | 0.461 | 0.467 | 1810 | 0.250 | 1.36 | 0.403 | 23.6 | 0.0797 |
| 9350 | 0.398 | 0.409 | 1770 | 0.102 | 1.69 | 0.396 | 33.1 | 0.103 |
| 20000 | 0.307 | 0.316 | 1790 | 0.121 | 1.65 | 0.392 | 35.9 | 0.111 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 42.0 | 0.346 | 0.486 | 0.168 | 0.148 | 0.645 | 6.27 | 4.29 |
| 1 | 21.1 | 0.360 | 0.431 | 0.209 | 0.126 | 1.58 | 6.46 | 4.46 |
| 2 | 24.0 | 0.380 | 0.429 | 0.190 | 0.114 | 1.44 | 6.88 | 4.78 |
| 3 | 23.5 | 0.456 | 0.383 | 0.161 | 0.114 | 1.56 | 6.97 | 5.18 |
| 4 | 24.4 | 0.518 | 0.357 | 0.125 | 0.0935 | 1.58 | 6.78 | 5.38 |
| 5 | 29.5 | 0.491 | 0.366 | 0.143 | 0.0860 | 1.40 | 7.04 | 5.30 |
| 6 | 33.3 | 0.538 | 0.366 | 0.0965 | 0.0898 | 1.39 | 7.27 | 5.52 |
| 7 | 30.3 | 0.536 | 0.342 | 0.122 | 0.0638 | 1.42 | 7.31 | 5.58 |
| 8 | 30.9 | 0.522 | 0.354 | 0.124 | 0.0637 | 1.33 | 7.36 | 5.58 |
| 9 | 32.6 | 0.514 | 0.329 | 0.157 | 0.0566 | 1.26 | 7.08 | 5.79 |
| 10 | 34.2 | 0.473 | 0.311 | 0.216 | 0.0517 | 1.27 | 6.89 | 6.00 |
| 11 | 33.0 | 0.486 | 0.343 | 0.171 | 0.0458 | 1.32 | 7.19 | 6.21 |
| 12 | 31.8 | 0.488 | 0.342 | 0.170 | 0.0394 | 1.29 | 7.26 | 6.35 |
| 13 | 30.6 | 0.488 | 0.346 | 0.166 | 0.0385 | 1.33 | 7.26 | 6.54 |
| 14 | 37.1 | 0.508 | 0.325 | 0.167 | 0.0401 | 1.36 | 7.28 | 6.69 |
| 15 | 43.2 | 0.483 | 0.294 | 0.223 | 0.0568 | 1.31 | 7.20 | 7.02 |
| 16 | 73.6 | 0.572 | 0.239 | 0.189 | 0.0518 | 1.29 | 6.74 | 7.46 |
| 17 | 69.2 | 0.650 | 0.179 | 0.171 | 0.0393 | 1.46 | 7.00 | 7.56 |
| 18 | 93.9 | 0.653 | 0.173 | 0.174 | 0.0366 | 1.63 | 6.90 | 7.93 |
| 19 | 124 | 0.675 | 0.137 | 0.188 | 0.0363 | 1.63 | 6.54 | 8.30 |
| 20 | 120 | 0.656 | 0.117 | 0.228 | 0.0306 | 1.85 | 6.48 | 8.23 |
| 21 | 125 | 0.659 | 0.0836 | 0.258 | 0.0263 | 2.47 | 6.33 | 8.11 |
| 22 | 97.8 | 0.618 | 0.0784 | 0.303 | 0.0212 | 3.13 | 6.29 | 7.79 |
| 23 | 87.3 | 0.629 | 0.0757 | 0.296 | 0.0199 | 3.71 | 6.48 | 7.64 |
| 24 | 95.1 | 0.573 | 0.0647 | 0.363 | 0.0198 | 3.83 | 6.52 | 7.73 |
| 25 | 119 | 0.598 | 0.0673 | 0.335 | 0.0183 | 3.48 | 6.54 | 8.10 |
| 26 | 169 | 0.603 | 0.0583 | 0.339 | 0.0262 | 3.06 | 6.20 | 8.66 |
| 27 | 119 | 0.375 | 0.0270 | 0.598 | 0.123 | 4.22 | 5.08 | 8.89 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.504
