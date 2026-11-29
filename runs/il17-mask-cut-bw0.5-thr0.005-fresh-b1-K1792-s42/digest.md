# Digest: il17-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42

## a. Header

- run: il17-mask-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: no trained correction
- config diff from the parent:
  - trainable.correction: recon_skip -> None
  - trainable.correction_lr: 3e-05 -> None
  - trainable.train: both -> mask

## b. Hypothesis and predictions

**Hypothesis**

Remove-one on Qwen3-1.7B, 64 a layer: the frozen form without the correction. Seed 42.

**Predictions**

- far above the frozen form with the correction (two to three times, as on Qwen3-0.6B)

## c. Health flags

- reached the count: yes (active_count 1789 against K 1792, -0.2%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.04% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.12 against train_kl_window_mean 1.21 over the last 10% of steps (-7.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.24 | 0.548 [+126.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.12 | 0.510 [+119.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 1.12 | 0.510 [+119.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1789 | 1792 | - | - |
| trained numbers (count) | 172032 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1700: spike: one training batch at 3.16 nats against a mean of 1.40 before it
- step 2400: selection numbers at 90% of their final movement
- step 3300: spike: one training batch at 2.78 nats against a mean of 1.25 before it
- step 3650: spike: one training batch at 2.58 nats against a mean of 1.20 before it
- step 4500: active_count within 1% of K from here on
- step 4750: best validation_kl on the probe batch: 1.09 nats
- step 5000: multiplier within 1% of its final value (1.30) from here on
- step 5000: kept set never stops changing (final rate 0.337 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.710 | 0 |
| 10 | 4.62 | 5.10 | 1580 | 0 | 0.000728 | 0.709 | 0 |
| 20 | 4.61 | 4.78 | 1590 | 0.324 | 0.00214 | 0.711 | 0 |
| 40 | 4.47 | 4.69 | 1610 | 0.209 | 0.00681 | 0.715 | 0 |
| 60 | 4.29 | 4.41 | 1660 | 0.278 | 0.0139 | 0.716 | 0 |
| 120 | 2.97 | 3.38 | 1990 | 1.23 | 0.0434 | 0.676 | 0 |
| 220 | 1.96 | 2.19 | 2090 | 4.19 | 0.0901 | 0.606 | 0 |
| 420 | 1.87 | 2.42 | 1730 | 5.64 | 0.201 | 0.554 | 0 |
| 800 | 1.54 | 1.71 | 1700 | 5.00 | 0.299 | 0.503 | 0 |
| 1450 | 1.31 | 1.39 | 1720 | 3.20 | 0.381 | 0.462 | 0 |
| 2700 | 1.20 | 1.30 | 1740 | 1.53 | 0.455 | 0.431 | 0 |
| 5000 | 1.12 | 1.22 | 1790 | 1.30 | 0.492 | 0.416 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 78.8 | 0.698 | 0 | 0.302 | 0.103 | 0.200 |
| 1 | 52.7 | 0.467 | 0 | 0.533 | 0.0597 | 0.285 |
| 2 | 44.1 | 0.631 | 0 | 0.369 | 0.0609 | 0.350 |
| 3 | 35.9 | 0.507 | 0 | 0.493 | 0.0595 | 0.403 |
| 4 | 38.2 | 0.674 | 0 | 0.326 | 0.0737 | 0.424 |
| 5 | 46.5 | 0.759 | 0 | 0.241 | 0.0651 | 0.383 |
| 6 | 48.3 | 0.797 | 0 | 0.203 | 0.0633 | 0.432 |
| 7 | 39.3 | 0.771 | 0 | 0.229 | 0.0486 | 0.481 |
| 8 | 41.7 | 0.797 | 0 | 0.203 | 0.0460 | 0.502 |
| 9 | 40.2 | 0.732 | 0 | 0.268 | 0.0445 | 0.452 |
| 10 | 55.7 | 0.604 | 0 | 0.396 | 0.0493 | 0.425 |
| 11 | 44.8 | 0.765 | 0 | 0.235 | 0.0431 | 0.460 |
| 12 | 45.2 | 0.784 | 0 | 0.216 | 0.0367 | 0.485 |
| 13 | 46.9 | 0.791 | 0 | 0.209 | 0.0313 | 0.561 |
| 14 | 62.2 | 0.816 | 0 | 0.184 | 0.0278 | 0.555 |
| 15 | 68.9 | 0.764 | 0 | 0.236 | 0.0297 | 0.549 |
| 16 | 136 | 0.824 | 0 | 0.176 | 0.0379 | 0.417 |
| 17 | 87.8 | 0.736 | 0 | 0.264 | 0.0267 | 0.480 |
| 18 | 91.3 | 0.750 | 0 | 0.250 | 0.0261 | 0.466 |
| 19 | 112 | 0.749 | 0 | 0.251 | 0.0305 | 0.409 |
| 20 | 98.7 | 0.670 | 0 | 0.330 | 0.0204 | 0.413 |
| 21 | 79.6 | 0.650 | 0 | 0.350 | 0.0159 | 0.447 |
| 22 | 68.4 | 0.593 | 0 | 0.407 | 0.0103 | 0.655 |
| 23 | 64.1 | 0.571 | 0 | 0.429 | 0.00761 | 0.848 |
| 24 | 63.1 | 0.456 | 0 | 0.544 | 0.00830 | 0.873 |
| 25 | 71.0 | 0.457 | 0 | 0.543 | 0.0101 | 0.822 |
| 26 | 70.7 | 0.329 | 0 | 0.671 | 0.0136 | 0.658 |
| 27 | 57.7 | 0.224 | 0 | 0.776 | 0.0241 | 0.328 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.506
