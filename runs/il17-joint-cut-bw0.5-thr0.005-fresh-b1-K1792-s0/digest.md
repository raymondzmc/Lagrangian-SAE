# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s0

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s0
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: f81c4cacd1
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 (data order 0) in place of 42, otherwise the method with the correction at 1e-4 on Qwen3-1.7B at 64 a layer, as run on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - optim.matrix_optimizer: (absent) -> adam
  - run.seed: 42 -> 0
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 the method with the correction at 1e-4 probed above top-k at every probe size (k = 5: 0.7506 against 0.7433)
and well above the 3e-5 method (0.7303). If the probing deficit at 64 a layer goes with the slower correction, the same
holds on seeds 0 and 1.

**Predictions**

- test KL above the 3e-5 method's on this seed and below top-k's (seed 42: 0.4918 against 0.4726 and 0.5475)
- sparse probing at k = 5 above top-k's on this seed (probing.json of `il17-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s0`)
  and above the 3e-5 method's

## c. Health flags

- reached the count: no (active_count 1709 against K 1792, -4.7%)
- NaN or spike: yes (0 non-finite values, 30 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.96% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.477 against train_kl_window_mean 0.515 over the last 10% of steps (-7.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.505 | - | - | 0.474 [+6.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.453 | - | - | 0.443 [+2.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.465 | - | - | 0.454 [+2.4%] |
| active_count, final step (neurons per token; nearer K is better) | 1709 | - | - | 1754 |
| trained numbers (count) | 235110400 | - | - | 235110400 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: selection numbers at 90% of their final movement
- step 1700: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 2.08 nats against a mean of 0.583 before it
- step 3650: spike: one training batch at 3.40 nats against a mean of 0.576 before it
- step 4900: best validation_kl on the probe batch: 0.463 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0213) from here on
- step 5000: kept set never stops changing (final rate 0.288 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000120)
- step 5000: spike: one training batch at 1.93 nats against a mean of 0.506 before it

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1530 | - | 0 | 0.697 | 0 | 0 |
| 10 | 3.06 | 4.27 | 2070 | 0.484 | 0.000753 | 0.681 | 0.254 | 0.00145 |
| 20 | 1.72 | 2.21 | 2850 | 1.45 | 0.00210 | 0.573 | 0.632 | 0.00306 |
| 40 | 0.851 | 0.971 | 3310 | 3.18 | 0.00713 | 0.511 | 1.27 | 0.00526 |
| 60 | 0.699 | 0.745 | 3430 | 5.30 | 0.0248 | 0.498 | 1.76 | 0.00581 |
| 120 | 0.667 | 0.713 | 2480 | 8.96 | 0.179 | 0.610 | 3.68 | 0.00797 |
| 220 | 0.751 | 0.807 | 1710 | 9.79 | 0.400 | 0.618 | 6.50 | 0.0113 |
| 420 | 0.692 | 0.735 | 1620 | 8.89 | 0.487 | 0.609 | 10.3 | 0.0140 |
| 800 | 0.648 | 0.707 | 1640 | 6.49 | 0.561 | 0.618 | 15.5 | 0.0170 |
| 1450 | 0.658 | 0.708 | 1690 | 2.55 | 0.653 | 0.619 | 22.9 | 0.0212 |
| 2700 | 0.564 | 0.574 | 1720 | 0.0597 | 0.660 | 0.617 | 28.7 | 0.0248 |
| 5000 | 0.465 | 0.530 | 1710 | 0.0213 | 0.639 | 0.596 | 30.4 | 0.0251 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 32.3 | 0.506 | 0.274 | 0.220 | 0.0886 | 0.334 | 2.47 | 2.67 |
| 1 | 38.6 | 0.431 | 0.269 | 0.300 | 0.0706 | 0.460 | 4.78 | 4.04 |
| 2 | 38.9 | 0.534 | 0.278 | 0.188 | 0.0893 | 0.637 | 5.39 | 4.29 |
| 3 | 37.9 | 0.516 | 0.214 | 0.270 | 0.0782 | 0.651 | 5.43 | 4.32 |
| 4 | 43.5 | 0.634 | 0.208 | 0.157 | 0.0740 | 0.682 | 5.67 | 4.25 |
| 5 | 56.0 | 0.678 | 0.198 | 0.125 | 0.0698 | 0.690 | 5.12 | 4.21 |
| 6 | 63.4 | 0.710 | 0.184 | 0.106 | 0.0657 | 0.723 | 5.78 | 4.36 |
| 7 | 51.1 | 0.693 | 0.183 | 0.124 | 0.0513 | 0.709 | 5.62 | 4.42 |
| 8 | 50.9 | 0.709 | 0.172 | 0.119 | 0.0488 | 0.725 | 5.72 | 4.44 |
| 9 | 43.7 | 0.680 | 0.150 | 0.170 | 0.0531 | 0.612 | 5.57 | 4.56 |
| 10 | 42.9 | 0.597 | 0.121 | 0.282 | 0.0551 | 0.546 | 5.37 | 4.71 |
| 11 | 40.8 | 0.690 | 0.136 | 0.174 | 0.0475 | 0.576 | 5.35 | 4.80 |
| 12 | 39.0 | 0.707 | 0.140 | 0.153 | 0.0406 | 0.595 | 5.34 | 4.91 |
| 13 | 40.8 | 0.710 | 0.135 | 0.155 | 0.0350 | 0.624 | 5.52 | 5.02 |
| 14 | 46.0 | 0.734 | 0.123 | 0.143 | 0.0340 | 0.616 | 5.45 | 5.11 |
| 15 | 46.4 | 0.697 | 0.113 | 0.190 | 0.0350 | 0.569 | 5.45 | 5.40 |
| 16 | 73.6 | 0.785 | 0.0674 | 0.148 | 0.0582 | 0.390 | 5.98 | 5.58 |
| 17 | 57.2 | 0.743 | 0.0548 | 0.203 | 0.0321 | 0.544 | 6.09 | 5.59 |
| 18 | 63.9 | 0.755 | 0.0462 | 0.199 | 0.0320 | 0.524 | 5.94 | 5.72 |
| 19 | 67.6 | 0.770 | 0.0321 | 0.198 | 0.0350 | 0.403 | 5.99 | 5.87 |
| 20 | 68.3 | 0.715 | 0.0263 | 0.259 | 0.0262 | 0.524 | 6.45 | 6.56 |
| 21 | 72.3 | 0.723 | 0.0201 | 0.257 | 0.0214 | 0.611 | 6.53 | 6.60 |
| 22 | 84.8 | 0.686 | 0.0171 | 0.297 | 0.0159 | 0.854 | 6.73 | 6.84 |
| 23 | 96.2 | 0.681 | 0.0159 | 0.303 | 0.0119 | 1.03 | 6.91 | 6.80 |
| 24 | 105 | 0.596 | 0.0117 | 0.392 | 0.0126 | 1.07 | 6.64 | 6.81 |
| 25 | 115 | 0.595 | 0.0107 | 0.394 | 0.0163 | 1.01 | 6.76 | 6.88 |
| 26 | 109 | 0.451 | 0.00890 | 0.540 | 0.0365 | 0.829 | 6.26 | 6.89 |
| 27 | 83.9 | 0.429 | 0.00377 | 0.568 | 0.0962 | 0.347 | 4.58 | 6.58 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
