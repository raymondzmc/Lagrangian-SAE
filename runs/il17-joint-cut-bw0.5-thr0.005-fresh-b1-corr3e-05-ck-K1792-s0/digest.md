# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K1792-s0

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K1792-s0
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: no (active_count 1754 against K 1792, -2.1%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.22% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.451 against train_kl_window_mean 0.476 over the last 10% of steps (-5.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.474 | 0.474 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.443 | 0.443 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.454 | 0.454 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1754 | 1754 | - | - |
| trained numbers (count) | 235110400 | 235110400 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: selection numbers at 90% of their final movement
- step 1700: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 3200: spike: one training batch at 1.08 nats against a mean of 0.509 before it
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: spike: one training batch at 1.11 nats against a mean of 0.477 before it
- step 4650: spike: one training batch at 0.998 nats against a mean of 0.473 before it
- step 4900: best validation_kl on the probe batch: 0.443 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0865) from here on
- step 5000: kept set never stops changing (final rate 0.280 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1530 | - | 0 | 0.697 | 0 | 0 |
| 10 | 4.23 | 5.03 | 1590 | 0.199 | 0.000735 | 0.701 | 0.0859 | 0.000561 |
| 20 | 3.30 | 3.54 | 1890 | 0.371 | 0.00216 | 0.701 | 0.241 | 0.00151 |
| 40 | 1.80 | 1.96 | 2770 | 1.65 | 0.00567 | 0.582 | 0.521 | 0.00280 |
| 60 | 1.05 | 1.27 | 2840 | 3.14 | 0.0122 | 0.573 | 0.735 | 0.00369 |
| 120 | 0.794 | 0.891 | 2470 | 6.76 | 0.104 | 0.612 | 1.30 | 0.00534 |
| 220 | 0.832 | 0.902 | 1700 | 7.84 | 0.292 | 0.626 | 2.06 | 0.00749 |
| 420 | 0.714 | 0.766 | 1590 | 6.54 | 0.342 | 0.606 | 3.16 | 0.00950 |
| 800 | 0.649 | 0.685 | 1580 | 3.45 | 0.373 | 0.598 | 4.64 | 0.0110 |
| 1450 | 0.552 | 0.597 | 1690 | 0.103 | 0.368 | 0.603 | 6.51 | 0.0124 |
| 2700 | 0.498 | 0.512 | 1710 | 0.117 | 0.378 | 0.582 | 8.51 | 0.0135 |
| 5000 | 0.454 | 0.479 | 1750 | 0.0865 | 0.377 | 0.565 | 9.24 | 0.0141 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 42.3 | 0.611 | 0.124 | 0.265 | 0.0777 | 0.182 | 0.509 | 0.512 |
| 1 | 41.8 | 0.440 | 0.145 | 0.415 | 0.0476 | 0.238 | 1.04 | 1.03 |
| 2 | 39.7 | 0.583 | 0.149 | 0.269 | 0.0588 | 0.359 | 1.42 | 1.19 |
| 3 | 37.5 | 0.517 | 0.113 | 0.370 | 0.0571 | 0.398 | 1.40 | 1.22 |
| 4 | 43.7 | 0.657 | 0.121 | 0.221 | 0.0634 | 0.431 | 1.56 | 1.20 |
| 5 | 53.2 | 0.714 | 0.115 | 0.171 | 0.0621 | 0.384 | 1.41 | 1.19 |
| 6 | 58.7 | 0.750 | 0.108 | 0.142 | 0.0562 | 0.409 | 1.59 | 1.24 |
| 7 | 46.4 | 0.727 | 0.111 | 0.162 | 0.0475 | 0.411 | 1.52 | 1.27 |
| 8 | 49.3 | 0.747 | 0.0998 | 0.153 | 0.0455 | 0.401 | 1.57 | 1.27 |
| 9 | 42.5 | 0.693 | 0.0892 | 0.218 | 0.0440 | 0.319 | 1.51 | 1.33 |
| 10 | 44.5 | 0.578 | 0.0753 | 0.347 | 0.0429 | 0.275 | 1.49 | 1.41 |
| 11 | 38.8 | 0.691 | 0.0876 | 0.221 | 0.0401 | 0.279 | 1.45 | 1.43 |
| 12 | 34.7 | 0.705 | 0.0973 | 0.198 | 0.0337 | 0.294 | 1.45 | 1.47 |
| 13 | 36.7 | 0.710 | 0.0927 | 0.197 | 0.0296 | 0.312 | 1.46 | 1.50 |
| 14 | 41.1 | 0.735 | 0.0854 | 0.180 | 0.0263 | 0.310 | 1.50 | 1.55 |
| 15 | 43.8 | 0.689 | 0.0793 | 0.231 | 0.0261 | 0.285 | 1.59 | 1.68 |
| 16 | 89.0 | 0.797 | 0.0425 | 0.161 | 0.0420 | 0.192 | 1.91 | 1.75 |
| 17 | 61.7 | 0.723 | 0.0326 | 0.244 | 0.0224 | 0.262 | 1.92 | 1.74 |
| 18 | 68.6 | 0.732 | 0.0274 | 0.241 | 0.0213 | 0.256 | 1.88 | 1.79 |
| 19 | 80.2 | 0.743 | 0.0186 | 0.238 | 0.0216 | 0.227 | 1.96 | 1.85 |
| 20 | 77.0 | 0.680 | 0.0154 | 0.305 | 0.0172 | 0.281 | 2.21 | 2.21 |
| 21 | 79.2 | 0.685 | 0.0120 | 0.303 | 0.0138 | 0.344 | 2.26 | 2.26 |
| 22 | 83.4 | 0.643 | 0.0102 | 0.347 | 0.00952 | 0.572 | 2.34 | 2.39 |
| 23 | 94.2 | 0.652 | 0.00900 | 0.339 | 0.00668 | 0.763 | 2.41 | 2.35 |
| 24 | 102 | 0.565 | 0.00640 | 0.428 | 0.00789 | 0.795 | 2.26 | 2.35 |
| 25 | 115 | 0.573 | 0.00518 | 0.422 | 0.00925 | 0.745 | 2.29 | 2.37 |
| 26 | 117 | 0.452 | 0.00373 | 0.545 | 0.0148 | 0.566 | 2.11 | 2.39 |
| 27 | 91.6 | 0.352 | 0.00131 | 0.646 | 0.0183 | 0.254 | 1.40 | 2.28 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
