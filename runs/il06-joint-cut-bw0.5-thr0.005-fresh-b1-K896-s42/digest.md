# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K896-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the kernel's width is 0.5 in place of 0.2
- config diff from the parent:
  - trainable.mask.bandwidth: 0.2 -> 0.5

## b. Hypothesis and predictions

**Hypothesis**

The same setting at 32 a layer, where done asks for not worse on average.

**Predictions**

- not worse than the kept form at this count (0.4619) by more than 1%

## c. Health flags

- reached the count: yes (active_count 894.5 against K 896.0, -0.2%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.451 against train_kl_window_mean 0.457 over the last 10% of steps (-1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.459 | 0.548 [-16.4%] | - | 0.462 [-0.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.447 | 0.529 [-15.6%] | - | 0.451 [-0.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.447 | 0.529 [-15.6%] | - | 0.452 [-1.2%] |
| active_count, final step (neurons per token; nearer K is better) | 894.5 | 896.0 | - | 878.5 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1250: selection numbers at 90% of their final movement
- step 1250: spike: one training batch at 1.75 nats against a mean of 0.642 before it
- step 2100: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 3000: spike: one training batch at 1.14 nats against a mean of 0.535 before it
- step 3400: spike: one training batch at 1.23 nats against a mean of 0.498 before it
- step 4800: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.445 nats
- step 5000: multiplier within 1% of its final value (0.114) from here on
- step 5000: kept set never stops changing (final rate 0.236 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000104)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.42 | - | 1050 | - | 0 | 0.618 | 0 | 0 |
| 10 | 2.95 | 3.24 | 1300 | 0.472 | 0.000872 | 0.596 | 0.158 | 0.00375 |
| 20 | 2.07 | 2.22 | 1440 | 1.19 | 0.00245 | 0.566 | 0.412 | 0.00875 |
| 40 | 1.15 | 1.22 | 1410 | 2.37 | 0.00925 | 0.579 | 0.878 | 0.0166 |
| 60 | 0.952 | 0.974 | 1310 | 3.40 | 0.0303 | 0.602 | 1.24 | 0.0194 |
| 120 | 0.899 | 0.924 | 920 | 4.41 | 0.168 | 0.622 | 2.53 | 0.0273 |
| 220 | 0.830 | 0.834 | 869 | 3.94 | 0.197 | 0.602 | 4.20 | 0.0344 |
| 420 | 0.731 | 0.730 | 853 | 3.17 | 0.227 | 0.585 | 6.29 | 0.0416 |
| 800 | 0.660 | 0.720 | 865 | 1.83 | 0.292 | 0.579 | 9.48 | 0.0516 |
| 1450 | 0.597 | 0.619 | 883 | 0.318 | 0.337 | 0.546 | 13.1 | 0.0601 |
| 2700 | 0.517 | 0.539 | 891 | 0.129 | 0.368 | 0.516 | 16.3 | 0.0688 |
| 5000 | 0.447 | 0.464 | 894 | 0.114 | 0.359 | 0.476 | 17.5 | 0.0735 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 24.3 | 0.441 | 0.354 | 0.205 | 0.103 | 0.178 | 2.44 | 2.03 |
| 1 | 19.4 | 0.410 | 0.312 | 0.278 | 0.174 | 0.393 | 2.75 | 2.20 |
| 2 | 18.3 | 0.421 | 0.327 | 0.252 | 0.0926 | 0.463 | 2.95 | 2.42 |
| 3 | 17.9 | 0.509 | 0.272 | 0.219 | 0.0809 | 0.474 | 3.23 | 2.56 |
| 4 | 20.6 | 0.580 | 0.266 | 0.154 | 0.0776 | 0.536 | 3.28 | 2.57 |
| 5 | 20.9 | 0.565 | 0.274 | 0.161 | 0.0722 | 0.507 | 3.26 | 2.52 |
| 6 | 22.2 | 0.621 | 0.266 | 0.113 | 0.0704 | 0.514 | 3.45 | 2.57 |
| 7 | 18.8 | 0.602 | 0.256 | 0.142 | 0.0505 | 0.510 | 3.39 | 2.62 |
| 8 | 17.9 | 0.595 | 0.258 | 0.147 | 0.0484 | 0.469 | 3.42 | 2.61 |
| 9 | 15.0 | 0.565 | 0.247 | 0.189 | 0.0463 | 0.342 | 3.21 | 2.68 |
| 10 | 15.1 | 0.493 | 0.232 | 0.275 | 0.0496 | 0.299 | 3.04 | 2.80 |
| 11 | 12.0 | 0.510 | 0.273 | 0.217 | 0.0406 | 0.299 | 2.94 | 2.86 |
| 12 | 10.7 | 0.501 | 0.278 | 0.221 | 0.0373 | 0.301 | 2.91 | 2.91 |
| 13 | 11.0 | 0.515 | 0.270 | 0.215 | 0.0332 | 0.351 | 2.96 | 3.00 |
| 14 | 12.8 | 0.536 | 0.254 | 0.211 | 0.0337 | 0.310 | 2.98 | 3.04 |
| 15 | 14.8 | 0.507 | 0.228 | 0.266 | 0.0406 | 0.276 | 2.98 | 3.21 |
| 16 | 30.7 | 0.622 | 0.168 | 0.210 | 0.0518 | 0.200 | 3.26 | 3.42 |
| 17 | 28.2 | 0.658 | 0.126 | 0.216 | 0.0383 | 0.238 | 3.61 | 3.52 |
| 18 | 36.8 | 0.660 | 0.122 | 0.218 | 0.0376 | 0.222 | 3.66 | 3.77 |
| 19 | 54.2 | 0.673 | 0.0935 | 0.233 | 0.0416 | 0.262 | 3.56 | 3.99 |
| 20 | 54.1 | 0.644 | 0.0793 | 0.277 | 0.0338 | 0.226 | 3.66 | 4.10 |
| 21 | 54.8 | 0.635 | 0.0595 | 0.305 | 0.0300 | 0.231 | 3.62 | 4.19 |
| 22 | 47.6 | 0.599 | 0.0533 | 0.348 | 0.0237 | 0.294 | 3.71 | 4.17 |
| 23 | 49.6 | 0.622 | 0.0491 | 0.329 | 0.0201 | 0.488 | 3.84 | 4.12 |
| 24 | 55.7 | 0.565 | 0.0381 | 0.397 | 0.0181 | 0.563 | 3.83 | 4.15 |
| 25 | 67.1 | 0.574 | 0.0387 | 0.387 | 0.0188 | 0.558 | 3.90 | 4.29 |
| 26 | 79.3 | 0.581 | 0.0346 | 0.384 | 0.0267 | 0.276 | 3.75 | 4.45 |
| 27 | 64.7 | 0.404 | 0.0144 | 0.581 | 0.0356 | 0.268 | 2.65 | 4.39 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
