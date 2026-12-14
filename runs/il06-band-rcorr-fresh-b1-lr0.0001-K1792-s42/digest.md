# Digest: il06-band-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il06-band-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 6c4c22e2d6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 16 -> 63
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 1792.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> (absent)
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

M3 (C) of the published baselines. A fixed mask that keeps every neuron equally often is a worse selection than a magnitude cut-off, and the correction makes up part of that.

**Predictions**

- test KL about where top-k + trained correction is (0.4310), above the fixed cut-off and the method (0.3632)
- the count drifts above K while the correction trains, as the fixed cut-off's did

## c. Health flags

- reached the count: no (active_count 2148 against K 1792, +19.9%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.464 against train_kl_window_mean 0.465 over the last 10% of steps (-0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.479 | 0.430 [+11.3%] | - | 0.361 [+32.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.480 | 0.422 [+13.5%] | - | 0.358 [+33.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.460 | 0.422 [+8.9%] | - | 0.352 [+30.8%] |
| active_count, final step (neurons per token; nearer K is better) | 2148 | 1792 | - | 1787 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 1.71 nats against a mean of 0.796 before it
- step 430: spike: one training batch at 1.75 nats against a mean of 0.851 before it
- step 1600: spike: one training batch at 1.31 nats against a mean of 0.602 before it
- step 2400: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.459 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.289 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.66 | - | 1710 | 0.247 | 0 | 0 |
| 10 | 4.74 | 4.68 | 2310 | 0.255 | 0.163 | 0.00512 |
| 20 | 3.45 | 3.77 | 2480 | 0.265 | 0.424 | 0.0120 |
| 40 | 1.75 | 1.99 | 2290 | 0.278 | 0.952 | 0.0232 |
| 60 | 1.25 | 1.32 | 2310 | 0.286 | 1.42 | 0.0259 |
| 120 | 1.00 | 1.02 | 2330 | 0.288 | 2.94 | 0.0343 |
| 220 | 0.916 | 0.897 | 2060 | 0.284 | 4.71 | 0.0441 |
| 420 | 0.875 | 0.851 | 2480 | 0.288 | 7.41 | 0.0585 |
| 800 | 0.695 | 0.731 | 2300 | 0.291 | 10.2 | 0.0701 |
| 1450 | 0.603 | 0.628 | 2370 | 0.295 | 13.6 | 0.0833 |
| 2700 | 0.519 | 0.535 | 2390 | 0.296 | 17.2 | 0.0975 |
| 5000 | 0.460 | 0.471 | 2150 | 0.296 | 18.6 | 0.106 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 65.0 | 0.465 | 0.323 | 0.211 | 0.0858 | 2.23 | 1.79 |
| 1 | 70.2 | 0.425 | 0.300 | 0.276 | 0.0686 | 2.88 | 2.24 |
| 2 | 74.1 | 0.458 | 0.312 | 0.230 | 0.0679 | 3.06 | 2.43 |
| 3 | 75.4 | 0.528 | 0.261 | 0.211 | 0.0643 | 3.15 | 2.50 |
| 4 | 85.0 | 0.586 | 0.264 | 0.150 | 0.0642 | 3.23 | 2.52 |
| 5 | 98.2 | 0.591 | 0.257 | 0.151 | 0.0592 | 3.19 | 2.48 |
| 6 | 106 | 0.645 | 0.247 | 0.108 | 0.0517 | 3.38 | 2.54 |
| 7 | 100.0 | 0.613 | 0.248 | 0.139 | 0.0412 | 3.30 | 2.58 |
| 8 | 105 | 0.623 | 0.240 | 0.136 | 0.0351 | 3.28 | 2.58 |
| 9 | 100 | 0.591 | 0.231 | 0.178 | 0.0350 | 3.18 | 2.67 |
| 10 | 96.9 | 0.525 | 0.225 | 0.250 | 0.0382 | 3.11 | 2.81 |
| 11 | 89.6 | 0.543 | 0.259 | 0.198 | 0.0325 | 3.22 | 2.90 |
| 12 | 88.3 | 0.559 | 0.254 | 0.187 | 0.0277 | 3.19 | 2.97 |
| 13 | 83.2 | 0.566 | 0.246 | 0.188 | 0.0233 | 3.24 | 3.06 |
| 14 | 85.1 | 0.570 | 0.245 | 0.185 | 0.0256 | 3.27 | 3.13 |
| 15 | 78.6 | 0.528 | 0.227 | 0.246 | 0.0313 | 3.26 | 3.32 |
| 16 | 74.6 | 0.594 | 0.189 | 0.217 | 0.0584 | 3.43 | 3.51 |
| 17 | 80.8 | 0.636 | 0.134 | 0.230 | 0.0357 | 3.93 | 3.70 |
| 18 | 75.4 | 0.605 | 0.147 | 0.248 | 0.0396 | 4.03 | 4.19 |
| 19 | 68.1 | 0.599 | 0.124 | 0.278 | 0.0502 | 3.95 | 4.56 |
| 20 | 64.4 | 0.552 | 0.116 | 0.332 | 0.0445 | 4.18 | 4.98 |
| 21 | 60.2 | 0.532 | 0.0907 | 0.377 | 0.0443 | 4.14 | 5.32 |
| 22 | 58.3 | 0.488 | 0.0842 | 0.427 | 0.0309 | 4.08 | 5.49 |
| 23 | 55.2 | 0.503 | 0.0851 | 0.412 | 0.0244 | 4.25 | 5.68 |
| 24 | 53.1 | 0.432 | 0.0705 | 0.497 | 0.0252 | 4.14 | 5.93 |
| 25 | 52.1 | 0.425 | 0.0744 | 0.501 | 0.0292 | 4.18 | 6.31 |
| 26 | 50.1 | 0.413 | 0.0678 | 0.519 | 0.0501 | 4.00 | 6.71 |
| 27 | 55.1 | 0.181 | 0.0310 | 0.788 | 0.162 | 2.77 | 6.62 |

## h. Anomalies

- the mask needs a scale of 1.07 on its selection numbers to keep exactly K
