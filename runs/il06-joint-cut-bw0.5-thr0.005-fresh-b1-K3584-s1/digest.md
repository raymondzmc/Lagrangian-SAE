# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s1

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s1
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Confirmation at 128 a layer of round 5's kept change (kernel width 0.5). At seed 42 it is 15.0% below the baseline on validation, at the pass line.

**Predictions**

- below this seed's kept-form run (0.2893 at seed 0, 0.2909 at seed 1) by 1% or more
- 15% below this seed's baseline is within reach only if the gain is at least the 2.1% seen at seed 42

## c. Health flags

- reached the count: yes (active_count 3586 against K 3584, +0.1%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.277 against train_kl_window_mean 0.289 over the last 10% of steps (-4.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.287 | 0.330 [-13.1%] | - | 0.291 [-1.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.273 | 0.320 [-14.9%] | - | 0.286 [-4.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.276 | 0.320 [-14.0%] | - | 0.287 [-3.8%] |
| active_count, final step (neurons per token; nearer K is better) | 3586 | 3584 | - | 3559 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 550: spike: one training batch at 1.68 nats against a mean of 0.497 before it
- step 1050: selection numbers at 90% of their final movement
- step 1100: spike: one training batch at 1.41 nats against a mean of 0.468 before it
- step 1250: spike: one training batch at 1.30 nats against a mean of 0.440 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3650: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.273 nats
- step 5000: multiplier within 1% of its final value (0.0764) from here on
- step 5000: kept set never stops changing (final rate 0.206 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.93 | - | 3700 | - | 0 | 0.749 | 0 | 0 |
| 10 | 0.994 | 1.25 | 4110 | 0.224 | 0.000933 | 0.742 | 0.150 | 0.00300 |
| 20 | 0.743 | 0.862 | 4170 | 0.447 | 0.00237 | 0.742 | 0.363 | 0.00657 |
| 40 | 0.567 | 0.599 | 4340 | 0.880 | 0.00576 | 0.731 | 0.754 | 0.0115 |
| 60 | 0.512 | 0.534 | 4280 | 1.30 | 0.0135 | 0.737 | 1.12 | 0.0139 |
| 120 | 0.515 | 0.509 | 3560 | 1.74 | 0.0969 | 0.739 | 2.65 | 0.0210 |
| 220 | 0.474 | 0.489 | 3500 | 1.60 | 0.138 | 0.731 | 4.41 | 0.0269 |
| 420 | 0.492 | 0.530 | 3490 | 1.40 | 0.210 | 0.722 | 7.37 | 0.0362 |
| 800 | 0.424 | 0.435 | 3530 | 0.653 | 0.229 | 0.702 | 10.0 | 0.0425 |
| 1450 | 0.425 | 0.471 | 3600 | 0.268 | 0.268 | 0.686 | 13.4 | 0.0510 |
| 2700 | 0.333 | 0.334 | 3580 | 0.0880 | 0.282 | 0.652 | 16.0 | 0.0568 |
| 5000 | 0.276 | 0.293 | 3590 | 0.0764 | 0.271 | 0.623 | 16.7 | 0.0585 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 121 | 0.487 | 0.319 | 0.194 | 0.0801 | 0.119 | 2.51 | 2.06 |
| 1 | 86.8 | 0.449 | 0.289 | 0.262 | 0.0671 | 0.243 | 2.99 | 2.40 |
| 2 | 83.8 | 0.470 | 0.287 | 0.243 | 0.0707 | 0.259 | 3.20 | 2.55 |
| 3 | 76.3 | 0.543 | 0.254 | 0.203 | 0.0626 | 0.282 | 3.20 | 2.67 |
| 4 | 78.1 | 0.601 | 0.254 | 0.145 | 0.0611 | 0.313 | 3.18 | 2.72 |
| 5 | 88.0 | 0.608 | 0.251 | 0.141 | 0.0587 | 0.297 | 3.18 | 2.68 |
| 6 | 89.9 | 0.657 | 0.242 | 0.101 | 0.0538 | 0.316 | 3.33 | 2.77 |
| 7 | 77.3 | 0.644 | 0.230 | 0.125 | 0.0379 | 0.339 | 3.29 | 2.79 |
| 8 | 78.6 | 0.645 | 0.229 | 0.126 | 0.0338 | 0.357 | 3.35 | 2.78 |
| 9 | 84.7 | 0.636 | 0.205 | 0.159 | 0.0305 | 0.296 | 3.24 | 2.79 |
| 10 | 99.1 | 0.589 | 0.190 | 0.221 | 0.0325 | 0.240 | 3.12 | 2.84 |
| 11 | 97.3 | 0.650 | 0.194 | 0.156 | 0.0286 | 0.236 | 3.19 | 2.85 |
| 12 | 98.6 | 0.641 | 0.190 | 0.169 | 0.0265 | 0.236 | 3.23 | 2.86 |
| 13 | 93.3 | 0.650 | 0.191 | 0.159 | 0.0223 | 0.287 | 3.23 | 2.92 |
| 14 | 106 | 0.667 | 0.177 | 0.157 | 0.0237 | 0.272 | 3.19 | 2.94 |
| 15 | 116 | 0.633 | 0.163 | 0.204 | 0.0278 | 0.235 | 3.17 | 3.05 |
| 16 | 195 | 0.736 | 0.113 | 0.151 | 0.0281 | 0.182 | 3.07 | 3.15 |
| 17 | 142 | 0.722 | 0.103 | 0.175 | 0.0220 | 0.204 | 3.27 | 3.20 |
| 18 | 166 | 0.732 | 0.0935 | 0.174 | 0.0205 | 0.192 | 3.30 | 3.29 |
| 19 | 217 | 0.739 | 0.0703 | 0.191 | 0.0205 | 0.242 | 3.20 | 3.38 |
| 20 | 193 | 0.707 | 0.0581 | 0.235 | 0.0168 | 0.187 | 3.12 | 3.40 |
| 21 | 184 | 0.690 | 0.0414 | 0.269 | 0.0145 | 0.186 | 3.07 | 3.38 |
| 22 | 154 | 0.646 | 0.0366 | 0.317 | 0.0116 | 0.316 | 3.14 | 3.31 |
| 23 | 147 | 0.669 | 0.0344 | 0.297 | 0.00976 | 0.460 | 3.22 | 3.29 |
| 24 | 156 | 0.617 | 0.0267 | 0.356 | 0.00884 | 0.460 | 3.23 | 3.30 |
| 25 | 180 | 0.642 | 0.0281 | 0.330 | 0.00870 | 0.376 | 3.26 | 3.39 |
| 26 | 221 | 0.645 | 0.0251 | 0.330 | 0.0135 | 0.196 | 3.09 | 3.47 |
| 27 | 156 | 0.436 | 0.0110 | 0.553 | 0.0307 | 0.261 | 2.36 | 3.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
