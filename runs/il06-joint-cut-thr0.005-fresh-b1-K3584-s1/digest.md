# Digest: il06-joint-cut-thr0.005-fresh-b1-K3584-s1

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K3584-s1
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

The second count the definition of done names. At 128 a layer the old joint arm is 10.1% below the baseline at seed 42; at 154 a layer (round 2, old text) the cut-off thresholds were 13.0% below where the old arm was 4.0%.

**Predictions**

- below this seed's baseline by 15% or more
- the gain over the old joint arm is larger at 128 than at 64 (it grew from 64 to 154 a layer in what has been seen)
- the count ends within 1% of K

## c. Health flags

- reached the count: yes (active_count 3559 against K 3584, -0.7%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.287 against train_kl_window_mean 0.294 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.291 | 0.330 [-11.9%] | - | 0.300 [-3.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.286 | 0.320 [-10.7%] | - | 0.286 [+0.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.287 | 0.320 [-10.6%] | - | 0.286 [+0.4%] |
| active_count, final step (neurons per token; nearer K is better) | 3559 | 3584 | - | 3579 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 700: selection numbers at 90% of their final movement
- step 1450: spike: one training batch at 1.28 nats against a mean of 0.425 before it
- step 1650: spike: one training batch at 1.35 nats against a mean of 0.432 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.09 nats against a mean of 0.337 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.281 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0611) from here on
- step 5000: kept set never stops changing (final rate 0.203 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.93 | - | 3700 | - | 0 | 0.749 | 0 | 0 |
| 10 | 1.15 | 1.26 | 4170 | 0.221 | 0.000860 | 0.732 | 0.150 | 0.00293 |
| 20 | 0.739 | 0.872 | 4180 | 0.449 | 0.00220 | 0.742 | 0.362 | 0.00651 |
| 40 | 0.559 | 0.599 | 4350 | 0.889 | 0.00533 | 0.731 | 0.750 | 0.0114 |
| 60 | 0.510 | 0.532 | 4290 | 1.33 | 0.0111 | 0.736 | 1.11 | 0.0138 |
| 120 | 0.513 | 0.506 | 3780 | 1.96 | 0.0744 | 0.743 | 2.69 | 0.0209 |
| 220 | 0.472 | 0.491 | 3490 | 1.88 | 0.135 | 0.729 | 4.41 | 0.0267 |
| 420 | 0.508 | 0.538 | 3510 | 1.78 | 0.217 | 0.725 | 7.57 | 0.0376 |
| 800 | 0.442 | 0.448 | 3470 | 0.754 | 0.233 | 0.701 | 10.3 | 0.0438 |
| 1450 | 0.456 | 0.522 | 3690 | 0.411 | 0.257 | 0.696 | 13.6 | 0.0520 |
| 2700 | 0.353 | 0.339 | 3560 | 0.0252 | 0.273 | 0.662 | 16.2 | 0.0577 |
| 5000 | 0.287 | 0.295 | 3560 | 0.0611 | 0.261 | 0.634 | 16.9 | 0.0594 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 115 | 0.486 | 0.319 | 0.195 | 0.0814 | 0.142 | 2.69 | 2.09 |
| 1 | 90.3 | 0.438 | 0.300 | 0.261 | 0.0787 | 0.239 | 3.05 | 2.46 |
| 2 | 86.0 | 0.464 | 0.294 | 0.242 | 0.0750 | 0.252 | 3.21 | 2.62 |
| 3 | 79.5 | 0.543 | 0.256 | 0.201 | 0.0667 | 0.274 | 3.23 | 2.73 |
| 4 | 81.9 | 0.601 | 0.255 | 0.144 | 0.0609 | 0.296 | 3.22 | 2.79 |
| 5 | 91.7 | 0.606 | 0.254 | 0.140 | 0.0611 | 0.290 | 3.22 | 2.74 |
| 6 | 94.5 | 0.655 | 0.244 | 0.101 | 0.0536 | 0.297 | 3.37 | 2.81 |
| 7 | 81.8 | 0.644 | 0.232 | 0.125 | 0.0389 | 0.315 | 3.29 | 2.84 |
| 8 | 82.7 | 0.644 | 0.230 | 0.126 | 0.0341 | 0.330 | 3.36 | 2.83 |
| 9 | 87.7 | 0.635 | 0.208 | 0.157 | 0.0318 | 0.278 | 3.27 | 2.83 |
| 10 | 99.8 | 0.588 | 0.191 | 0.221 | 0.0336 | 0.236 | 3.16 | 2.89 |
| 11 | 98.5 | 0.649 | 0.196 | 0.156 | 0.0290 | 0.233 | 3.20 | 2.89 |
| 12 | 99.5 | 0.640 | 0.192 | 0.168 | 0.0260 | 0.241 | 3.24 | 2.91 |
| 13 | 97.0 | 0.653 | 0.191 | 0.156 | 0.0226 | 0.276 | 3.26 | 2.97 |
| 14 | 110 | 0.665 | 0.178 | 0.157 | 0.0240 | 0.263 | 3.22 | 3.01 |
| 15 | 115 | 0.632 | 0.165 | 0.204 | 0.0280 | 0.231 | 3.21 | 3.11 |
| 16 | 181 | 0.731 | 0.116 | 0.153 | 0.0301 | 0.168 | 3.16 | 3.23 |
| 17 | 137 | 0.719 | 0.104 | 0.176 | 0.0231 | 0.209 | 3.37 | 3.28 |
| 18 | 158 | 0.729 | 0.0956 | 0.175 | 0.0215 | 0.191 | 3.37 | 3.35 |
| 19 | 200 | 0.736 | 0.0714 | 0.192 | 0.0223 | 0.210 | 3.24 | 3.44 |
| 20 | 181 | 0.704 | 0.0591 | 0.237 | 0.0180 | 0.183 | 3.17 | 3.46 |
| 21 | 176 | 0.688 | 0.0422 | 0.270 | 0.0148 | 0.186 | 3.12 | 3.44 |
| 22 | 154 | 0.644 | 0.0375 | 0.318 | 0.0115 | 0.304 | 3.18 | 3.38 |
| 23 | 151 | 0.668 | 0.0345 | 0.297 | 0.00994 | 0.419 | 3.26 | 3.34 |
| 24 | 159 | 0.615 | 0.0267 | 0.358 | 0.00896 | 0.424 | 3.27 | 3.36 |
| 25 | 181 | 0.639 | 0.0285 | 0.332 | 0.00889 | 0.360 | 3.30 | 3.44 |
| 26 | 213 | 0.642 | 0.0253 | 0.333 | 0.0141 | 0.216 | 3.13 | 3.53 |
| 27 | 158 | 0.433 | 0.0112 | 0.556 | 0.0308 | 0.256 | 2.40 | 3.42 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
