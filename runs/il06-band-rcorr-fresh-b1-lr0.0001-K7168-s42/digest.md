# Digest: il06-band-rcorr-fresh-b1-lr0.0001-K7168-s42

## a. Header

- run: il06-band-rcorr-fresh-b1-lr0.0001-K7168-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 16 -> 63
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 7168.0
  - trainable.mask.k: [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 2... -> (absent)
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

M3 (C) of the published baselines. A fixed mask that keeps every neuron equally often is a worse selection than a magnitude cut-off, and the correction makes up part of that.

**Predictions**

- test KL about where top-k + trained correction is (0.2539), above the fixed cut-off and the method (0.2252)
- the count drifts above K while the correction trains, as the fixed cut-off's did

## c. Health flags

- reached the count: no (active_count 9084 against K 7168, +26.7%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.64% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.255 against train_kl_window_mean 0.266 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.295 | 0.261 [+12.9%] | - | 0.227 [+29.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.283 | 0.247 [+14.9%] | - | 0.216 [+31.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.256 | 0.247 [+3.8%] | - | 0.215 [+19.2%] |
| active_count, final step (neurons per token; nearer K is better) | 9084 | 7168 | - | 7138 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 330: spike: one training batch at 1.41 nats against a mean of 0.458 before it
- step 410: spike: one training batch at 1.16 nats against a mean of 0.465 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2200: output_share_from_bypass at 90% of its final value
- step 2400: bypass matrix at 90% of its final norm
- step 3400: spike: one training batch at 0.726 nats against a mean of 0.294 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.252 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.246 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.10 | - | 6070 | 0.383 | 0 | 0 |
| 10 | 1.28 | 1.66 | 7530 | 0.395 | 0.167 | 0.00374 |
| 20 | 0.844 | 1.07 | 7680 | 0.401 | 0.397 | 0.00776 |
| 40 | 0.609 | 0.660 | 7850 | 0.405 | 0.822 | 0.0132 |
| 60 | 0.526 | 0.542 | 7970 | 0.405 | 1.17 | 0.0152 |
| 120 | 0.486 | 0.485 | 7970 | 0.405 | 2.60 | 0.0213 |
| 220 | 0.439 | 0.450 | 8110 | 0.406 | 4.30 | 0.0284 |
| 420 | 0.448 | 0.433 | 9080 | 0.407 | 7.28 | 0.0395 |
| 800 | 0.385 | 0.422 | 9220 | 0.407 | 10.1 | 0.0482 |
| 1450 | 0.350 | 0.368 | 9500 | 0.408 | 13.2 | 0.0573 |
| 2700 | 0.305 | 0.321 | 9620 | 0.408 | 16.0 | 0.0665 |
| 5000 | 0.256 | 0.269 | 9080 | 0.408 | 16.7 | 0.0712 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 257 | 0.510 | 0.298 | 0.192 | 0.0646 | 2.45 | 2.02 |
| 1 | 269 | 0.478 | 0.272 | 0.250 | 0.0509 | 2.99 | 2.30 |
| 2 | 287 | 0.528 | 0.264 | 0.208 | 0.0590 | 3.11 | 2.37 |
| 3 | 286 | 0.581 | 0.225 | 0.194 | 0.0508 | 3.09 | 2.44 |
| 4 | 313 | 0.636 | 0.226 | 0.138 | 0.0497 | 3.04 | 2.48 |
| 5 | 354 | 0.649 | 0.218 | 0.133 | 0.0420 | 3.04 | 2.41 |
| 6 | 363 | 0.692 | 0.210 | 0.0980 | 0.0349 | 3.15 | 2.48 |
| 7 | 350 | 0.674 | 0.205 | 0.122 | 0.0259 | 3.08 | 2.51 |
| 8 | 362 | 0.675 | 0.201 | 0.124 | 0.0237 | 3.14 | 2.49 |
| 9 | 354 | 0.652 | 0.188 | 0.160 | 0.0212 | 3.03 | 2.53 |
| 10 | 356 | 0.603 | 0.177 | 0.220 | 0.0243 | 2.96 | 2.63 |
| 11 | 357 | 0.661 | 0.181 | 0.158 | 0.0191 | 3.07 | 2.65 |
| 12 | 362 | 0.661 | 0.174 | 0.166 | 0.0176 | 3.08 | 2.68 |
| 13 | 353 | 0.672 | 0.171 | 0.157 | 0.0141 | 3.12 | 2.76 |
| 14 | 358 | 0.674 | 0.166 | 0.160 | 0.0163 | 3.11 | 2.84 |
| 15 | 341 | 0.634 | 0.155 | 0.210 | 0.0202 | 3.14 | 2.99 |
| 16 | 333 | 0.699 | 0.126 | 0.175 | 0.0329 | 3.06 | 3.16 |
| 17 | 341 | 0.707 | 0.103 | 0.189 | 0.0185 | 3.30 | 3.27 |
| 18 | 334 | 0.708 | 0.102 | 0.191 | 0.0209 | 3.37 | 3.51 |
| 19 | 323 | 0.708 | 0.0785 | 0.213 | 0.0253 | 3.38 | 3.72 |
| 20 | 321 | 0.673 | 0.0689 | 0.258 | 0.0208 | 3.31 | 3.86 |
| 21 | 313 | 0.654 | 0.0535 | 0.293 | 0.0195 | 3.30 | 4.00 |
| 22 | 308 | 0.619 | 0.0503 | 0.331 | 0.0139 | 3.28 | 3.98 |
| 23 | 300 | 0.633 | 0.0491 | 0.318 | 0.0107 | 3.40 | 4.02 |
| 24 | 300 | 0.574 | 0.0414 | 0.384 | 0.0110 | 3.42 | 4.17 |
| 25 | 299 | 0.589 | 0.0453 | 0.365 | 0.0131 | 3.52 | 4.43 |
| 26 | 293 | 0.572 | 0.0433 | 0.384 | 0.0294 | 3.42 | 4.84 |
| 27 | 299 | 0.291 | 0.0250 | 0.684 | 0.116 | 2.78 | 5.01 |

## h. Anomalies

- the mask needs a scale of 1.13 on its selection numbers to keep exactly K
