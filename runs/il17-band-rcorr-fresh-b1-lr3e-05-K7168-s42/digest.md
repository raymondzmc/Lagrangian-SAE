# Digest: il17-band-rcorr-fresh-b1-lr3e-05-K7168-s42

## a. Header

- run: il17-band-rcorr-fresh-b1-lr3e-05-K7168-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.clip: (absent) -> torch
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 64 -> 250
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 7168.0
  - ... and 6 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 8471 against K 7168, +18.2%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.10% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.335 against train_kl_window_mean 0.340 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.363 | 0.295 [+23.0%] | - | 0.258 [+40.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.365 | 0.273 [+33.5%] | - | 0.248 [+46.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.333 | 0.273 [+21.8%] | - | 0.249 [+33.7%] |
| active_count, final step (neurons per token; nearer K is better) | 8471 | 7168 | - | 7043 |
| trained numbers (count) | 234938368 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2350: re-mixing matrix at 90% of its final change
- step 2400: output_share_from_bypass at 90% of its final value
- step 2650: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.760 nats against a mean of 0.366 before it
- step 3450: spike: one training batch at 1.04 nats against a mean of 0.351 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4050: best validation_kl on the probe batch: 0.331 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.331 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.62 | - | 4500 | 0.269 | 0 | 0 |
| 10 | 4.59 | 4.68 | 5700 | 0.285 | 0.103 | 0.000913 |
| 20 | 3.61 | 3.55 | 8100 | 0.307 | 0.288 | 0.00209 |
| 40 | 1.48 | 1.69 | 8610 | 0.324 | 0.643 | 0.00359 |
| 60 | 0.999 | 1.03 | 8360 | 0.328 | 0.951 | 0.00480 |
| 120 | 0.627 | 0.620 | 8460 | 0.334 | 1.73 | 0.00639 |
| 220 | 0.531 | 0.558 | 8730 | 0.335 | 2.67 | 0.00757 |
| 420 | 0.489 | 0.491 | 8610 | 0.338 | 4.02 | 0.00923 |
| 800 | 0.435 | 0.443 | 8580 | 0.338 | 5.95 | 0.0114 |
| 1450 | 0.384 | 0.412 | 8870 | 0.341 | 8.29 | 0.0137 |
| 2700 | 0.356 | 0.360 | 8740 | 0.342 | 10.6 | 0.0164 |
| 5000 | 0.333 | 0.335 | 8470 | 0.341 | 11.3 | 0.0178 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 239 | 0.603 | 0.162 | 0.235 | 0.0349 | 1.38 | 1.42 |
| 1 | 266 | 0.487 | 0.141 | 0.371 | 0.0320 | 1.84 | 1.62 |
| 2 | 278 | 0.619 | 0.145 | 0.236 | 0.0351 | 1.96 | 1.62 |
| 3 | 296 | 0.550 | 0.109 | 0.340 | 0.0382 | 1.92 | 1.63 |
| 4 | 307 | 0.669 | 0.123 | 0.207 | 0.0370 | 1.94 | 1.63 |
| 5 | 359 | 0.731 | 0.113 | 0.156 | 0.0383 | 1.86 | 1.62 |
| 6 | 371 | 0.759 | 0.108 | 0.133 | 0.0357 | 1.93 | 1.65 |
| 7 | 351 | 0.731 | 0.112 | 0.157 | 0.0305 | 1.91 | 1.69 |
| 8 | 373 | 0.753 | 0.103 | 0.144 | 0.0243 | 1.96 | 1.70 |
| 9 | 374 | 0.706 | 0.0910 | 0.203 | 0.0247 | 1.93 | 1.76 |
| 10 | 377 | 0.620 | 0.0723 | 0.308 | 0.0242 | 1.97 | 1.82 |
| 11 | 359 | 0.724 | 0.0815 | 0.195 | 0.0204 | 1.97 | 1.84 |
| 12 | 337 | 0.750 | 0.0834 | 0.167 | 0.0196 | 2.02 | 1.88 |
| 13 | 326 | 0.754 | 0.0805 | 0.165 | 0.0161 | 2.06 | 1.94 |
| 14 | 322 | 0.779 | 0.0740 | 0.147 | 0.0141 | 2.11 | 1.99 |
| 15 | 305 | 0.731 | 0.0711 | 0.198 | 0.0158 | 2.13 | 2.11 |
| 16 | 321 | 0.798 | 0.0457 | 0.157 | 0.0445 | 2.32 | 2.19 |
| 17 | 291 | 0.736 | 0.0355 | 0.229 | 0.0144 | 2.40 | 2.23 |
| 18 | 286 | 0.736 | 0.0328 | 0.231 | 0.0153 | 2.43 | 2.41 |
| 19 | 276 | 0.743 | 0.0235 | 0.234 | 0.0209 | 2.51 | 2.55 |
| 20 | 268 | 0.676 | 0.0185 | 0.305 | 0.0137 | 2.49 | 2.77 |
| 21 | 265 | 0.673 | 0.0149 | 0.312 | 0.0121 | 2.51 | 2.84 |
| 22 | 263 | 0.633 | 0.0122 | 0.355 | 0.00888 | 2.49 | 2.91 |
| 23 | 257 | 0.634 | 0.0118 | 0.355 | 0.00720 | 2.55 | 2.96 |
| 24 | 244 | 0.541 | 0.00893 | 0.450 | 0.00802 | 2.42 | 3.04 |
| 25 | 241 | 0.546 | 0.00803 | 0.446 | 0.0103 | 2.42 | 3.12 |
| 26 | 235 | 0.419 | 0.00614 | 0.574 | 0.0235 | 2.20 | 3.17 |
| 27 | 281 | 0.225 | 0.00232 | 0.773 | 0.0648 | 1.52 | 3.07 |

## h. Anomalies

- the mask needs a scale of 1.07 on its selection numbers to keep exactly K
