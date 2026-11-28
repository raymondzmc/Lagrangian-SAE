# Digest: il06-joint-fresh-b2-lr0.0001-K1792-s42

## a. Header

- run: il06-joint-fresh-b2-lr0.0001-K1792-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 10000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 2 times 40,000 contexts, each read once; the correction at 0.0001
- config diff from the parent:
  - optim.train_contexts: 40000 -> 80000
  - trainable.mask.average_from_step: 4750 -> 9500

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b2-lr0.0001-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: no (active_count 1770 against K 1792, -1.2%)
- NaN or spike: yes (0 non-finite values, 5 of 239 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.02% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.335 against train_kl_window_mean 0.343 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.339 | 0.398 [-14.7%] | 0.989 [-65.7%] | 0.379 [-10.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.335 | 0.395 [-15.2%] | 0.961 [-65.2%] | 0.363 [-7.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.333 | 0.395 [-15.5%] | 0.957 [-65.1%] | 0.362 [-7.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1770 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 10000 | 10000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2350: spike: one training batch at 1.34 nats against a mean of 0.509 before it
- step 2950: spike: one training batch at 1.45 nats against a mean of 0.495 before it
- step 3400: selection numbers at 90% of their final movement
- step 3650: spike: one training batch at 1.25 nats against a mean of 0.470 before it
- step 4350: output_share_from_bypass at 90% of its final value
- step 4550: re-mixing matrix at 90% of its final change
- step 4850: bypass matrix at 90% of its final norm
- step 9800: best validation_kl on the probe batch: 0.330 nats
- step 10000: active_count never settles within 1% of K
- step 10000: multiplier within 1% of its final value (0.0836) from here on
- step 10000: kept set never stops changing (final rate 0.210 per 100 steps)
- step 10000: correction never stops changing (final ratio 0.000101)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 3.77 | 3.80 | 5030 | 1.91 | 0.00526 | 0.174 | 0.167 | 0.00412 |
| 20 | 2.12 | 2.41 | 4140 | 3.24 | 0.0207 | 0.201 | 0.397 | 0.00904 |
| 40 | 1.15 | 1.27 | 3040 | 4.73 | 0.0979 | 0.253 | 0.840 | 0.0165 |
| 80 | 0.962 | 1.04 | 1730 | 5.15 | 0.348 | 0.312 | 1.58 | 0.0234 |
| 160 | 0.790 | 0.791 | 1710 | 4.62 | 0.452 | 0.340 | 3.44 | 0.0309 |
| 320 | 0.677 | 0.697 | 1690 | 3.68 | 0.514 | 0.360 | 5.02 | 0.0350 |
| 650 | 0.562 | 0.585 | 1730 | 2.18 | 0.637 | 0.386 | 7.47 | 0.0403 |
| 1250 | 0.521 | 0.532 | 1760 | 0.469 | 0.788 | 0.399 | 10.8 | 0.0484 |
| 2500 | 0.492 | 0.504 | 1750 | 0.229 | 1.06 | 0.412 | 16.8 | 0.0634 |
| 5000 | 0.424 | 0.430 | 1770 | 0.0947 | 1.29 | 0.408 | 22.3 | 0.0769 |
| 10000 | 0.333 | 0.343 | 1770 | 0.0836 | 1.30 | 0.408 | 24.1 | 0.0826 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 46.9 | 0.416 | 0.392 | 0.192 | 0.105 | 0.532 | 3.47 | 2.70 |
| 1 | 26.8 | 0.389 | 0.353 | 0.257 | 0.133 | 1.07 | 3.93 | 2.95 |
| 2 | 26.7 | 0.409 | 0.358 | 0.233 | 0.0936 | 1.00 | 4.30 | 3.30 |
| 3 | 24.2 | 0.490 | 0.311 | 0.199 | 0.0788 | 1.09 | 4.48 | 3.48 |
| 4 | 25.3 | 0.554 | 0.303 | 0.143 | 0.0769 | 1.13 | 4.46 | 3.56 |
| 5 | 31.3 | 0.537 | 0.308 | 0.155 | 0.0735 | 1.02 | 4.52 | 3.49 |
| 6 | 35.2 | 0.589 | 0.303 | 0.108 | 0.0651 | 1.00 | 4.76 | 3.61 |
| 7 | 29.0 | 0.575 | 0.291 | 0.135 | 0.0492 | 1.03 | 4.70 | 3.67 |
| 8 | 31.4 | 0.573 | 0.291 | 0.137 | 0.0477 | 0.987 | 4.73 | 3.65 |
| 9 | 31.6 | 0.553 | 0.273 | 0.175 | 0.0443 | 0.936 | 4.52 | 3.79 |
| 10 | 35.9 | 0.506 | 0.251 | 0.243 | 0.0433 | 0.945 | 4.41 | 3.95 |
| 11 | 33.9 | 0.526 | 0.284 | 0.190 | 0.0376 | 0.974 | 4.60 | 4.07 |
| 12 | 31.3 | 0.528 | 0.282 | 0.190 | 0.0344 | 0.981 | 4.60 | 4.12 |
| 13 | 30.8 | 0.540 | 0.280 | 0.180 | 0.0313 | 1.01 | 4.59 | 4.24 |
| 14 | 37.8 | 0.562 | 0.258 | 0.180 | 0.0326 | 1.04 | 4.68 | 4.32 |
| 15 | 40.9 | 0.533 | 0.233 | 0.234 | 0.0383 | 1.07 | 4.66 | 4.56 |
| 16 | 91.7 | 0.658 | 0.165 | 0.177 | 0.0416 | 1.05 | 4.54 | 4.78 |
| 17 | 66.4 | 0.677 | 0.138 | 0.185 | 0.0353 | 1.20 | 4.86 | 4.86 |
| 18 | 86.8 | 0.683 | 0.134 | 0.183 | 0.0324 | 1.33 | 4.97 | 5.21 |
| 19 | 120 | 0.701 | 0.104 | 0.195 | 0.0353 | 1.40 | 4.80 | 5.46 |
| 20 | 113 | 0.676 | 0.0896 | 0.235 | 0.0283 | 1.63 | 4.77 | 5.54 |
| 21 | 115 | 0.671 | 0.0639 | 0.265 | 0.0241 | 2.09 | 4.70 | 5.53 |
| 22 | 93.5 | 0.630 | 0.0579 | 0.313 | 0.0194 | 2.67 | 4.67 | 5.39 |
| 23 | 85.6 | 0.643 | 0.0549 | 0.302 | 0.0174 | 3.25 | 4.81 | 5.31 |
| 24 | 89.6 | 0.583 | 0.0457 | 0.372 | 0.0164 | 3.38 | 4.78 | 5.37 |
| 25 | 114 | 0.608 | 0.0458 | 0.346 | 0.0162 | 3.11 | 4.84 | 5.58 |
| 26 | 159 | 0.618 | 0.0395 | 0.342 | 0.0230 | 2.71 | 4.63 | 5.87 |
| 27 | 115 | 0.416 | 0.0176 | 0.566 | 0.0580 | 3.43 | 3.55 | 5.98 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.496
