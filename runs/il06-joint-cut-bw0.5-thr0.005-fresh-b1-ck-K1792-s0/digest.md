# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s0

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-ck-K1792-s0
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 1775 against K 1792, -0.9%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.374 against train_kl_window_mean 0.379 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.375 | 0.375 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.371 | 0.371 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.371 | 0.371 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1775 | 1775 | - | - |
| trained numbers (count) | 58834944 | 58834944 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1100: selection numbers at 90% of their final movement
- step 1650: spike: one training batch at 1.31 nats against a mean of 0.506 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 2700: spike: one training batch at 1.64 nats against a mean of 0.462 before it
- step 3750: active_count within 1% of K from here on
- step 4600: spike: one training batch at 1.01 nats against a mean of 0.385 before it
- step 4900: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.371 nats
- step 5000: multiplier within 1% of its final value (0.0432) from here on
- step 5000: kept set never stops changing (final rate 0.213 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 1970 | - | 0 | 0.670 | 0 | 0 |
| 10 | 2.29 | 2.16 | 2350 | 0.354 | 0.000945 | 0.658 | 0.165 | 0.00351 |
| 20 | 1.35 | 1.46 | 2440 | 0.760 | 0.00248 | 0.650 | 0.412 | 0.00807 |
| 40 | 0.777 | 0.939 | 2490 | 1.54 | 0.00705 | 0.650 | 0.847 | 0.0140 |
| 60 | 0.730 | 0.765 | 2370 | 2.33 | 0.0209 | 0.665 | 1.24 | 0.0173 |
| 120 | 0.695 | 0.710 | 1810 | 2.96 | 0.136 | 0.669 | 2.55 | 0.0231 |
| 220 | 0.614 | 0.627 | 1730 | 2.63 | 0.167 | 0.654 | 4.18 | 0.0296 |
| 420 | 0.628 | 0.629 | 1750 | 2.22 | 0.244 | 0.657 | 7.24 | 0.0391 |
| 800 | 0.521 | 0.535 | 1720 | 0.982 | 0.257 | 0.627 | 9.77 | 0.0452 |
| 1450 | 0.491 | 0.500 | 1770 | 0.220 | 0.295 | 0.607 | 12.8 | 0.0529 |
| 2700 | 0.455 | 0.481 | 1820 | 0.248 | 0.329 | 0.580 | 16.3 | 0.0608 |
| 5000 | 0.371 | 0.367 | 1780 | 0.0432 | 0.321 | 0.536 | 17.2 | 0.0643 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 53.0 | 0.436 | 0.373 | 0.191 | 0.110 | 0.151 | 2.74 | 2.38 |
| 1 | 39.5 | 0.413 | 0.327 | 0.260 | 0.0759 | 0.331 | 3.04 | 2.42 |
| 2 | 35.6 | 0.448 | 0.328 | 0.224 | 0.0827 | 0.384 | 3.18 | 2.60 |
| 3 | 32.4 | 0.523 | 0.263 | 0.213 | 0.0751 | 0.401 | 3.21 | 2.70 |
| 4 | 33.6 | 0.589 | 0.259 | 0.153 | 0.0711 | 0.457 | 3.21 | 2.74 |
| 5 | 39.2 | 0.584 | 0.262 | 0.153 | 0.0665 | 0.430 | 3.20 | 2.68 |
| 6 | 41.3 | 0.638 | 0.253 | 0.109 | 0.0610 | 0.438 | 3.38 | 2.75 |
| 7 | 36.3 | 0.624 | 0.242 | 0.135 | 0.0447 | 0.453 | 3.30 | 2.78 |
| 8 | 35.7 | 0.619 | 0.245 | 0.137 | 0.0402 | 0.433 | 3.37 | 2.76 |
| 9 | 33.5 | 0.598 | 0.226 | 0.176 | 0.0408 | 0.321 | 3.17 | 2.80 |
| 10 | 35.8 | 0.542 | 0.208 | 0.249 | 0.0400 | 0.260 | 3.08 | 2.89 |
| 11 | 31.9 | 0.586 | 0.228 | 0.186 | 0.0362 | 0.259 | 3.14 | 2.92 |
| 12 | 30.2 | 0.578 | 0.230 | 0.193 | 0.0330 | 0.264 | 3.15 | 2.95 |
| 13 | 30.0 | 0.593 | 0.225 | 0.182 | 0.0287 | 0.317 | 3.20 | 3.04 |
| 14 | 37.0 | 0.615 | 0.207 | 0.178 | 0.0293 | 0.287 | 3.25 | 3.08 |
| 15 | 42.0 | 0.586 | 0.188 | 0.227 | 0.0354 | 0.252 | 3.21 | 3.18 |
| 16 | 92.4 | 0.709 | 0.127 | 0.164 | 0.0374 | 0.189 | 3.20 | 3.30 |
| 17 | 63.9 | 0.698 | 0.110 | 0.192 | 0.0302 | 0.215 | 3.42 | 3.36 |
| 18 | 81.8 | 0.705 | 0.106 | 0.189 | 0.0299 | 0.202 | 3.44 | 3.56 |
| 19 | 113 | 0.711 | 0.0802 | 0.209 | 0.0307 | 0.257 | 3.44 | 3.71 |
| 20 | 105 | 0.683 | 0.0670 | 0.250 | 0.0250 | 0.209 | 3.42 | 3.75 |
| 21 | 105 | 0.669 | 0.0485 | 0.282 | 0.0217 | 0.202 | 3.38 | 3.78 |
| 22 | 88.3 | 0.630 | 0.0431 | 0.326 | 0.0167 | 0.312 | 3.42 | 3.71 |
| 23 | 87.8 | 0.651 | 0.0396 | 0.309 | 0.0149 | 0.470 | 3.52 | 3.67 |
| 24 | 96.2 | 0.596 | 0.0310 | 0.373 | 0.0131 | 0.515 | 3.50 | 3.70 |
| 25 | 114 | 0.615 | 0.0324 | 0.353 | 0.0129 | 0.494 | 3.56 | 3.79 |
| 26 | 137 | 0.621 | 0.0283 | 0.350 | 0.0195 | 0.253 | 3.39 | 3.88 |
| 27 | 104 | 0.436 | 0.0125 | 0.552 | 0.0337 | 0.222 | 2.59 | 3.80 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
