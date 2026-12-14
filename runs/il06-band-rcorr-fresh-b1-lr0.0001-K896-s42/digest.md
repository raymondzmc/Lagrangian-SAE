# Digest: il06-band-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il06-band-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 6c4c22e2d6
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 16 -> 63
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 896.0
  - trainable.mask.k: [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, ... -> (absent)
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

M3 (C) of the published baselines. A fixed mask that keeps every neuron equally often is a worse selection than a magnitude cut-off, and the correction makes up part of that.

**Predictions**

- test KL about where top-k + trained correction is (0.5455), above the fixed cut-off and the method (0.4557)
- the count drifts above K while the correction trains, as the fixed cut-off's did

## c. Health flags

- reached the count: no (active_count 1045 against K 896.0, +16.6%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.28% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.619 against train_kl_window_mean 0.606 over the last 10% of steps (+2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.613 | 0.548 [+11.8%] | - | 0.459 [+33.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.627 | 0.529 [+18.4%] | - | 0.447 [+40.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.610 | 0.529 [+15.3%] | - | 0.447 [+36.6%] |
| active_count, final step (neurons per token; nearer K is better) | 1045 | 896.0 | - | 894.5 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 2.05 nats against a mean of 0.925 before it
- step 2350: output_share_from_bypass at 90% of its final value
- step 2600: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 5000: best validation_kl on the probe batch: 0.610 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.332 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000121)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.39 | - | 898 | 0.222 | 0 | 0 |
| 10 | 5.51 | 5.13 | 958 | 0.215 | 0.152 | 0.00631 |
| 20 | 4.58 | 4.61 | 1280 | 0.218 | 0.402 | 0.0149 |
| 40 | 3.04 | 3.34 | 1340 | 0.231 | 0.883 | 0.0255 |
| 60 | 2.00 | 2.12 | 1200 | 0.247 | 1.45 | 0.0359 |
| 120 | 1.42 | 1.40 | 1140 | 0.254 | 3.08 | 0.0461 |
| 220 | 1.23 | 1.20 | 1080 | 0.252 | 4.90 | 0.0570 |
| 420 | 1.08 | 1.05 | 1070 | 0.255 | 7.31 | 0.0720 |
| 800 | 0.880 | 0.925 | 1090 | 0.257 | 10.4 | 0.0872 |
| 1450 | 0.786 | 0.795 | 1130 | 0.263 | 14.2 | 0.103 |
| 2700 | 0.668 | 0.686 | 1190 | 0.265 | 18.2 | 0.117 |
| 5000 | 0.610 | 0.620 | 1040 | 0.264 | 20.0 | 0.128 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.9 | 0.414 | 0.370 | 0.215 | 0.104 | 2.48 | 1.96 |
| 1 | 37.0 | 0.388 | 0.328 | 0.284 | 0.0920 | 2.89 | 2.28 |
| 2 | 38.4 | 0.423 | 0.340 | 0.237 | 0.0860 | 3.09 | 2.48 |
| 3 | 38.3 | 0.493 | 0.289 | 0.218 | 0.0764 | 3.34 | 2.57 |
| 4 | 45.0 | 0.564 | 0.283 | 0.153 | 0.0750 | 3.49 | 2.58 |
| 5 | 52.0 | 0.559 | 0.282 | 0.159 | 0.0685 | 3.45 | 2.53 |
| 6 | 57.7 | 0.614 | 0.273 | 0.113 | 0.0645 | 3.70 | 2.61 |
| 7 | 54.3 | 0.578 | 0.275 | 0.147 | 0.0492 | 3.59 | 2.65 |
| 8 | 57.7 | 0.596 | 0.263 | 0.141 | 0.0414 | 3.55 | 2.64 |
| 9 | 55.1 | 0.567 | 0.252 | 0.182 | 0.0431 | 3.42 | 2.76 |
| 10 | 53.0 | 0.486 | 0.245 | 0.269 | 0.0445 | 3.30 | 2.90 |
| 11 | 47.1 | 0.497 | 0.289 | 0.214 | 0.0375 | 3.38 | 3.01 |
| 12 | 46.7 | 0.517 | 0.289 | 0.194 | 0.0325 | 3.37 | 3.08 |
| 13 | 44.2 | 0.520 | 0.280 | 0.200 | 0.0287 | 3.44 | 3.18 |
| 14 | 44.6 | 0.525 | 0.281 | 0.194 | 0.0301 | 3.49 | 3.25 |
| 15 | 40.5 | 0.481 | 0.263 | 0.256 | 0.0363 | 3.42 | 3.46 |
| 16 | 37.8 | 0.556 | 0.217 | 0.227 | 0.0703 | 3.86 | 3.67 |
| 17 | 40.8 | 0.588 | 0.160 | 0.252 | 0.0474 | 4.41 | 3.93 |
| 18 | 35.3 | 0.539 | 0.176 | 0.285 | 0.0505 | 4.46 | 4.47 |
| 19 | 29.3 | 0.519 | 0.155 | 0.326 | 0.0662 | 4.20 | 4.88 |
| 20 | 25.6 | 0.473 | 0.142 | 0.384 | 0.0580 | 4.66 | 5.41 |
| 21 | 22.8 | 0.453 | 0.112 | 0.434 | 0.0598 | 4.59 | 5.83 |
| 22 | 21.1 | 0.400 | 0.103 | 0.497 | 0.0441 | 4.53 | 6.08 |
| 23 | 19.1 | 0.404 | 0.107 | 0.489 | 0.0339 | 4.70 | 6.36 |
| 24 | 17.4 | 0.327 | 0.0867 | 0.586 | 0.0350 | 4.38 | 6.65 |
| 25 | 16.9 | 0.308 | 0.0902 | 0.602 | 0.0390 | 4.36 | 7.03 |
| 26 | 15.7 | 0.298 | 0.0843 | 0.618 | 0.0663 | 4.12 | 7.42 |
| 27 | 18.4 | 0.120 | 0.0349 | 0.845 | 0.214 | 2.73 | 7.21 |

## h. Anomalies

- the mask needs a scale of 1.05 on its selection numbers to keep exactly K
