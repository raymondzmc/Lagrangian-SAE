# Digest: il06-joint-cut-thr0.005-fresh-b1-K3584-s0

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K3584-s0
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The second count the definition of done names. At 128 a layer the old joint arm is 10.1% below the baseline at seed 42; at 154 a layer (round 2, old text) the cut-off thresholds were 13.0% below where the old arm was 4.0%.

**Predictions**

- below this seed's baseline by 15% or more
- the gain over the old joint arm is larger at 128 than at 64 (it grew from 64 to 154 a layer in what has been seen)
- the count ends within 1% of K

## c. Health flags

- reached the count: no (active_count 3514 against K 3584, -1.9%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.99% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.280 against train_kl_window_mean 0.292 over the last 10% of steps (-4.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.289 | 0.338 [-14.4%] | - | 0.300 [-3.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.281 | 0.326 [-13.9%] | - | 0.286 [-1.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.280 | 0.326 [-14.2%] | - | 0.286 [-2.0%] |
| active_count, final step (neurons per token; nearer K is better) | 3514 | 3584 | - | 3579 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.27 nats against a mean of 0.417 before it
- step 1100: selection numbers at 90% of their final movement
- step 1650: output_share_from_bypass at 90% of its final value
- step 1900: re-mixing matrix at 90% of its final change
- step 1900: bypass matrix at 90% of its final norm
- step 2100: spike: one training batch at 1.000 nats against a mean of 0.385 before it
- step 2700: spike: one training batch at 1.68 nats against a mean of 0.373 before it
- step 4650: best validation_kl on the probe batch: 0.277 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0226) from here on
- step 5000: kept set never stops changing (final rate 0.200 per 100 steps)
- step 5000: correction_update_to_weight_ratio under 1e-4 from here on

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.94 | - | 3690 | - | 0 | 0.750 | 0 | 0 |
| 10 | 1.39 | 1.32 | 4130 | 0.214 | 0.000861 | 0.736 | 0.147 | 0.00287 |
| 20 | 0.877 | 0.914 | 4310 | 0.456 | 0.00220 | 0.725 | 0.360 | 0.00631 |
| 40 | 0.568 | 0.614 | 4380 | 0.886 | 0.00545 | 0.728 | 0.748 | 0.0112 |
| 60 | 0.518 | 0.534 | 4270 | 1.33 | 0.0114 | 0.736 | 1.11 | 0.0137 |
| 120 | 0.478 | 0.510 | 3700 | 1.95 | 0.0744 | 0.743 | 2.54 | 0.0199 |
| 220 | 0.444 | 0.475 | 3510 | 1.79 | 0.127 | 0.727 | 4.27 | 0.0262 |
| 420 | 0.490 | 0.474 | 3620 | 1.54 | 0.176 | 0.728 | 6.87 | 0.0350 |
| 800 | 0.429 | 0.417 | 3470 | 0.730 | 0.206 | 0.701 | 9.59 | 0.0409 |
| 1450 | 0.396 | 0.414 | 3520 | 0.211 | 0.249 | 0.684 | 13.1 | 0.0498 |
| 2700 | 0.345 | 0.380 | 3620 | 0.142 | 0.271 | 0.660 | 16.4 | 0.0572 |
| 5000 | 0.280 | 0.285 | 3510 | 0.0226 | 0.258 | 0.630 | 16.9 | 0.0590 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 121 | 0.514 | 0.280 | 0.206 | 0.0734 | 0.136 | 2.09 | 1.74 |
| 1 | 94.3 | 0.447 | 0.288 | 0.265 | 0.0670 | 0.229 | 2.98 | 2.42 |
| 2 | 87.8 | 0.478 | 0.303 | 0.219 | 0.0794 | 0.250 | 3.27 | 2.70 |
| 3 | 80.0 | 0.539 | 0.256 | 0.205 | 0.0664 | 0.270 | 3.38 | 2.86 |
| 4 | 80.9 | 0.601 | 0.252 | 0.147 | 0.0614 | 0.293 | 3.28 | 2.92 |
| 5 | 88.7 | 0.601 | 0.254 | 0.145 | 0.0610 | 0.283 | 3.24 | 2.87 |
| 6 | 91.4 | 0.649 | 0.247 | 0.104 | 0.0536 | 0.292 | 3.41 | 2.96 |
| 7 | 77.7 | 0.638 | 0.233 | 0.129 | 0.0386 | 0.313 | 3.40 | 2.98 |
| 8 | 80.2 | 0.638 | 0.234 | 0.129 | 0.0350 | 0.324 | 3.41 | 2.95 |
| 9 | 84.4 | 0.629 | 0.211 | 0.160 | 0.0319 | 0.276 | 3.26 | 2.94 |
| 10 | 98.0 | 0.585 | 0.192 | 0.223 | 0.0328 | 0.229 | 3.23 | 2.99 |
| 11 | 94.4 | 0.642 | 0.197 | 0.160 | 0.0282 | 0.228 | 3.24 | 2.97 |
| 12 | 95.1 | 0.637 | 0.195 | 0.168 | 0.0268 | 0.237 | 3.28 | 2.99 |
| 13 | 92.6 | 0.649 | 0.194 | 0.157 | 0.0223 | 0.272 | 3.29 | 3.03 |
| 14 | 106 | 0.665 | 0.178 | 0.156 | 0.0239 | 0.258 | 3.26 | 3.06 |
| 15 | 113 | 0.634 | 0.165 | 0.200 | 0.0279 | 0.224 | 3.23 | 3.13 |
| 16 | 176 | 0.733 | 0.115 | 0.152 | 0.0289 | 0.170 | 3.17 | 3.23 |
| 17 | 134 | 0.718 | 0.104 | 0.178 | 0.0228 | 0.205 | 3.34 | 3.29 |
| 18 | 156 | 0.727 | 0.0947 | 0.178 | 0.0221 | 0.185 | 3.36 | 3.36 |
| 19 | 199 | 0.733 | 0.0718 | 0.196 | 0.0222 | 0.214 | 3.27 | 3.49 |
| 20 | 180 | 0.703 | 0.0598 | 0.237 | 0.0180 | 0.185 | 3.19 | 3.50 |
| 21 | 174 | 0.685 | 0.0427 | 0.272 | 0.0154 | 0.187 | 3.14 | 3.49 |
| 22 | 153 | 0.643 | 0.0374 | 0.319 | 0.0111 | 0.300 | 3.20 | 3.43 |
| 23 | 148 | 0.662 | 0.0346 | 0.304 | 0.0103 | 0.408 | 3.27 | 3.38 |
| 24 | 157 | 0.610 | 0.0275 | 0.362 | 0.00890 | 0.416 | 3.27 | 3.41 |
| 25 | 180 | 0.634 | 0.0287 | 0.338 | 0.00862 | 0.361 | 3.29 | 3.47 |
| 26 | 214 | 0.638 | 0.0255 | 0.336 | 0.0141 | 0.212 | 3.13 | 3.55 |
| 27 | 158 | 0.433 | 0.0110 | 0.556 | 0.0325 | 0.256 | 2.41 | 3.45 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
