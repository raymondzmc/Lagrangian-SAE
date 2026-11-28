# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s0

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s0
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Confirmation at 128 a layer of round 5's kept change (kernel width 0.5). At seed 42 it is 15.0% below the baseline on validation, at the pass line.

**Predictions**

- below this seed's kept-form run (0.2893 at seed 0, 0.2909 at seed 1) by 1% or more
- 15% below this seed's baseline is within reach only if the gain is at least the 2.1% seen at seed 42

## c. Health flags

- reached the count: no (active_count 3546 against K 3584, -1.1%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.279 against train_kl_window_mean 0.294 over the last 10% of steps (-5.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.291 | 0.338 [-13.9%] | - | 0.289 [+0.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.278 | 0.326 [-14.7%] | - | 0.281 [-1.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.277 | 0.326 [-15.0%] | - | 0.280 [-0.9%] |
| active_count, final step (neurons per token; nearer K is better) | 3546 | 3584 | - | 3514 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 400: spike: one training batch at 1.51 nats against a mean of 0.500 before it
- step 1100: selection numbers at 90% of their final movement
- step 1700: spike: one training batch at 1.54 nats against a mean of 0.430 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 1800: spike: one training batch at 1.27 nats against a mean of 0.413 before it
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4700: best validation_kl on the probe batch: 0.274 nats
- step 4900: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0284) from here on
- step 5000: kept set never stops changing (final rate 0.196 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.94 | - | 3690 | - | 0 | 0.750 | 0 | 0 |
| 10 | 1.38 | 1.32 | 4140 | 0.214 | 0.000932 | 0.735 | 0.147 | 0.00288 |
| 20 | 0.893 | 0.910 | 4320 | 0.461 | 0.00238 | 0.723 | 0.360 | 0.00632 |
| 40 | 0.576 | 0.615 | 4350 | 0.867 | 0.00594 | 0.729 | 0.749 | 0.0112 |
| 60 | 0.520 | 0.539 | 4250 | 1.29 | 0.0139 | 0.736 | 1.11 | 0.0136 |
| 120 | 0.483 | 0.514 | 3580 | 1.72 | 0.0965 | 0.740 | 2.54 | 0.0200 |
| 220 | 0.459 | 0.472 | 3480 | 1.52 | 0.131 | 0.727 | 4.28 | 0.0263 |
| 420 | 0.476 | 0.455 | 3520 | 1.27 | 0.193 | 0.719 | 7.20 | 0.0353 |
| 800 | 0.443 | 0.421 | 3440 | 0.540 | 0.217 | 0.699 | 9.71 | 0.0411 |
| 1450 | 0.380 | 0.412 | 3570 | 0.181 | 0.256 | 0.680 | 12.9 | 0.0488 |
| 2700 | 0.361 | 0.418 | 3660 | 0.309 | 0.289 | 0.662 | 16.5 | 0.0578 |
| 5000 | 0.277 | 0.285 | 3550 | 0.0284 | 0.272 | 0.620 | 17.0 | 0.0587 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.515 | 0.280 | 0.205 | 0.0832 | 0.118 | 2.09 | 1.73 |
| 1 | 91.6 | 0.456 | 0.285 | 0.259 | 0.0682 | 0.237 | 2.96 | 2.38 |
| 2 | 85.7 | 0.656 | 0.200 | 0.144 | 0.0752 | 0.255 | 3.22 | 2.61 |
| 3 | 77.0 | 0.540 | 0.256 | 0.204 | 0.0647 | 0.282 | 3.31 | 2.78 |
| 4 | 76.9 | 0.602 | 0.252 | 0.146 | 0.0634 | 0.311 | 3.28 | 2.84 |
| 5 | 85.8 | 0.602 | 0.253 | 0.145 | 0.0582 | 0.300 | 3.19 | 2.80 |
| 6 | 87.8 | 0.652 | 0.246 | 0.102 | 0.0549 | 0.318 | 3.42 | 2.89 |
| 7 | 75.1 | 0.640 | 0.234 | 0.127 | 0.0395 | 0.340 | 3.40 | 2.92 |
| 8 | 76.1 | 0.638 | 0.233 | 0.129 | 0.0348 | 0.359 | 3.40 | 2.91 |
| 9 | 81.6 | 0.628 | 0.212 | 0.159 | 0.0323 | 0.299 | 3.36 | 2.91 |
| 10 | 97.1 | 0.587 | 0.191 | 0.221 | 0.0335 | 0.241 | 3.25 | 2.96 |
| 11 | 94.4 | 0.645 | 0.196 | 0.159 | 0.0292 | 0.234 | 3.25 | 2.96 |
| 12 | 97.1 | 0.639 | 0.193 | 0.168 | 0.0268 | 0.237 | 3.28 | 2.98 |
| 13 | 90.6 | 0.649 | 0.192 | 0.159 | 0.0231 | 0.288 | 3.29 | 3.03 |
| 14 | 106 | 0.667 | 0.177 | 0.156 | 0.0241 | 0.270 | 3.25 | 3.06 |
| 15 | 115 | 0.634 | 0.163 | 0.202 | 0.0293 | 0.232 | 3.22 | 3.13 |
| 16 | 193 | 0.735 | 0.115 | 0.150 | 0.0288 | 0.180 | 3.24 | 3.23 |
| 17 | 139 | 0.717 | 0.103 | 0.180 | 0.0229 | 0.204 | 3.37 | 3.25 |
| 18 | 164 | 0.729 | 0.0942 | 0.177 | 0.0219 | 0.191 | 3.38 | 3.36 |
| 19 | 216 | 0.736 | 0.0705 | 0.194 | 0.0209 | 0.245 | 3.27 | 3.47 |
| 20 | 192 | 0.706 | 0.0590 | 0.235 | 0.0169 | 0.192 | 3.19 | 3.48 |
| 21 | 180 | 0.687 | 0.0420 | 0.271 | 0.0151 | 0.191 | 3.17 | 3.47 |
| 22 | 151 | 0.644 | 0.0376 | 0.319 | 0.0108 | 0.316 | 3.22 | 3.43 |
| 23 | 144 | 0.663 | 0.0345 | 0.302 | 0.0103 | 0.462 | 3.28 | 3.40 |
| 24 | 152 | 0.611 | 0.0271 | 0.362 | 0.00898 | 0.470 | 3.28 | 3.42 |
| 25 | 177 | 0.637 | 0.0290 | 0.334 | 0.00886 | 0.389 | 3.32 | 3.49 |
| 26 | 218 | 0.642 | 0.0259 | 0.333 | 0.0141 | 0.202 | 3.14 | 3.58 |
| 27 | 155 | 0.437 | 0.0110 | 0.552 | 0.0319 | 0.266 | 2.51 | 3.48 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
