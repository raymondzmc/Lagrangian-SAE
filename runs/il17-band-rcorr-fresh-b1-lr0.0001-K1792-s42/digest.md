# Digest: il17-band-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il17-band-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.clip: (absent) -> torch
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 64 -> 250
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 1792.0
  - ... and 6 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 3329 against K 1792, +85.7%)
- NaN or spike: yes (0 non-finite values, 26 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.518 against train_kl_window_mean 0.543 over the last 10% of steps (-4.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.679 | 0.548 [+23.9%] | - | 0.473 [+43.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.695 | 0.510 [+36.3%] | - | 0.436 [+59.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.512 | 0.510 [+0.4%] | - | 0.437 [+17.2%] |
| active_count, final step (neurons per token; nearer K is better) | 3329 | 1792 | - | 1762 |
| trained numbers (count) | 234938368 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 400: spike: one training batch at 3.01 nats against a mean of 0.850 before it
- step 850: spike: one training batch at 3.22 nats against a mean of 0.914 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2300: output_share_from_bypass at 90% of its final value
- step 2350: spike: one training batch at 2.21 nats against a mean of 0.636 before it
- step 2550: bypass matrix at 90% of its final norm
- step 4800: best validation_kl on the probe batch: 0.511 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.361 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000123)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.68 | - | 1430 | 0.191 | 0 | 0 |
| 10 | 5.92 | 5.96 | 1550 | 0.192 | 0.243 | 0.00246 |
| 20 | 5.36 | 5.67 | 2160 | 0.200 | 0.568 | 0.00535 |
| 40 | 4.41 | 4.49 | 2770 | 0.221 | 1.27 | 0.00848 |
| 60 | 2.87 | 2.92 | 2970 | 0.239 | 1.98 | 0.0117 |
| 120 | 1.19 | 1.25 | 2950 | 0.265 | 4.56 | 0.0155 |
| 220 | 0.933 | 1.03 | 3030 | 0.267 | 6.99 | 0.0174 |
| 420 | 0.854 | 0.925 | 3370 | 0.264 | 10.7 | 0.0208 |
| 800 | 1.02 | 0.914 | 3810 | 0.257 | 16.8 | 0.0270 |
| 1450 | 0.723 | 0.740 | 3870 | 0.266 | 23.6 | 0.0310 |
| 2700 | 0.644 | 0.665 | 3790 | 0.265 | 29.2 | 0.0361 |
| 5000 | 0.512 | 0.540 | 3330 | 0.275 | 30.8 | 0.0385 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 59.8 | 0.490 | 0.287 | 0.223 | 0.0809 | 3.10 | 3.01 |
| 1 | 93.0 | 0.435 | 0.245 | 0.320 | 0.0647 | 4.60 | 3.53 |
| 2 | 93.1 | 0.548 | 0.253 | 0.199 | 0.0682 | 5.23 | 3.66 |
| 3 | 99.8 | 0.511 | 0.210 | 0.279 | 0.0670 | 5.10 | 3.87 |
| 4 | 111 | 0.626 | 0.216 | 0.158 | 0.0648 | 5.20 | 3.85 |
| 5 | 149 | 0.679 | 0.197 | 0.124 | 0.0624 | 5.07 | 3.82 |
| 6 | 164 | 0.706 | 0.186 | 0.108 | 0.0598 | 5.66 | 3.95 |
| 7 | 146 | 0.679 | 0.192 | 0.129 | 0.0467 | 5.43 | 4.11 |
| 8 | 158 | 0.698 | 0.184 | 0.118 | 0.0428 | 5.40 | 4.21 |
| 9 | 172 | 0.674 | 0.161 | 0.164 | 0.0440 | 5.65 | 4.40 |
| 10 | 181 | 0.621 | 0.124 | 0.255 | 0.0424 | 5.69 | 4.49 |
| 11 | 186 | 0.706 | 0.135 | 0.159 | 0.0374 | 5.46 | 4.61 |
| 12 | 177 | 0.727 | 0.134 | 0.139 | 0.0305 | 5.56 | 4.71 |
| 13 | 169 | 0.731 | 0.130 | 0.139 | 0.0272 | 5.85 | 4.84 |
| 14 | 167 | 0.753 | 0.120 | 0.128 | 0.0257 | 6.02 | 4.93 |
| 15 | 156 | 0.716 | 0.113 | 0.171 | 0.0297 | 5.71 | 5.23 |
| 16 | 161 | 0.778 | 0.0731 | 0.149 | 0.0759 | 6.64 | 5.44 |
| 17 | 136 | 0.751 | 0.0559 | 0.193 | 0.0319 | 6.89 | 5.49 |
| 18 | 120 | 0.732 | 0.0561 | 0.212 | 0.0359 | 6.90 | 5.97 |
| 19 | 103 | 0.734 | 0.0433 | 0.223 | 0.0470 | 6.91 | 6.28 |
| 20 | 87.2 | 0.661 | 0.0397 | 0.299 | 0.0337 | 6.95 | 7.17 |
| 21 | 77.4 | 0.651 | 0.0334 | 0.316 | 0.0305 | 7.05 | 7.48 |
| 22 | 67.4 | 0.604 | 0.0294 | 0.366 | 0.0252 | 6.64 | 7.73 |
| 23 | 60.7 | 0.598 | 0.0289 | 0.373 | 0.0199 | 7.09 | 7.88 |
| 24 | 56.1 | 0.485 | 0.0225 | 0.493 | 0.0228 | 6.39 | 8.23 |
| 25 | 58.1 | 0.481 | 0.0213 | 0.498 | 0.0282 | 5.93 | 8.61 |
| 26 | 55.5 | 0.347 | 0.0155 | 0.637 | 0.0494 | 5.10 | 8.57 |
| 27 | 64.4 | 0.168 | 0.00703 | 0.825 | 0.120 | 3.35 | 8.03 |

## h. Anomalies

- the mask needs a scale of 1.28 on its selection numbers to keep exactly K
