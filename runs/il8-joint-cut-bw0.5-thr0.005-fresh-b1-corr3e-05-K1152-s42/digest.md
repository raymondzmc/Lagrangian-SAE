# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1152-s42

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1152-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 820.7 against K 1152, -28.8%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.74% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.881 against train_kl_window_mean 0.973 over the last 10% of steps (-9.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.906 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.815 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.877 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 820.7 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 8.02 nats against a mean of 1.24 before it
- step 900: output_share_from_bypass at 90% of its final value
- step 950: selection numbers at 90% of their final movement
- step 1150: spike: one training batch at 5.31 nats against a mean of 1.64 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2450: spike: one training batch at 3.31 nats against a mean of 1.13 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.865 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.362 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.44 | - | 957 | - | 0 | 0.455 | 0 | 0 |
| 10 | 5.85 | 5.73 | 1390 | 0.136 | 0.000421 | 0.621 | 0.177 | 0.00434 |
| 20 | 5.31 | 5.51 | 2300 | 2.05 | 0.00147 | 0.470 | 0.450 | 0.00928 |
| 40 | 1.20 | 1.61 | 4120 | 8.54 | 0.0180 | 0.265 | 1.16 | 0.0130 |
| 60 | 1.00 | 1.16 | 3930 | 13.5 | 0.0621 | 0.276 | 1.86 | 0.0169 |
| 120 | 0.953 | 1.05 | 2570 | 23.9 | 0.280 | 0.376 | 3.96 | 0.0255 |
| 220 | 2.74 | 3.08 | 2250 | 33.2 | 0.588 | 0.339 | 7.24 | 0.0621 |
| 420 | 1.33 | 1.39 | 1270 | 41.7 | 1.05 | 0.445 | 10.8 | 0.0531 |
| 800 | 1.18 | 1.24 | 1000 | 40.1 | 1.29 | 0.440 | 14.5 | 0.0618 |
| 1450 | 1.32 | 1.42 | 1040 | 44.4 | 1.60 | 0.412 | 20.9 | 0.0845 |
| 2700 | 1.01 | 1.11 | 919 | 24.9 | 1.59 | 0.432 | 25.0 | 0.0811 |
| 5000 | 0.877 | 0.960 | 821 | 0 | 1.58 | 0.428 | 26.3 | 0.0823 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.57 | 0.242 | 0.499 | 0.259 | 0.667 | 1.01 | 4.56 | 4.64 |
| 1 | 13.1 | 0.257 | 0.598 | 0.144 | 0.209 | 1.11 | 4.50 | 3.44 |
| 2 | 43.4 | 0.308 | 0.590 | 0.103 | 1.34 | 1.40 | 4.56 | 3.52 |
| 3 | 21.9 | 0.404 | 0.478 | 0.119 | 0.0688 | 1.54 | 4.60 | 3.60 |
| 4 | 16.6 | 0.391 | 0.355 | 0.254 | 0.0468 | 1.56 | 4.50 | 3.53 |
| 5 | 31.9 | 0.490 | 0.270 | 0.240 | 0.0403 | 1.79 | 4.45 | 3.53 |
| 6 | 57.7 | 0.582 | 0.225 | 0.192 | 0.0600 | 2.06 | 4.26 | 3.54 |
| 7 | 44.2 | 0.635 | 0.241 | 0.124 | 0.0330 | 1.78 | 4.38 | 3.58 |
| 8 | 25.1 | 0.654 | 0.230 | 0.116 | 0.0457 | 1.96 | 4.26 | 3.61 |
| 9 | 16.4 | 0.611 | 0.242 | 0.147 | 0.0495 | 1.70 | 3.97 | 3.59 |
| 10 | 10.5 | 0.575 | 0.250 | 0.175 | 0.0516 | 1.54 | 4.28 | 3.54 |
| 11 | 11.7 | 0.560 | 0.254 | 0.186 | 0.0552 | 1.59 | 4.19 | 3.54 |
| 12 | 12.7 | 0.568 | 0.236 | 0.196 | 0.0508 | 1.59 | 3.96 | 3.58 |
| 13 | 11.9 | 0.571 | 0.259 | 0.170 | 0.0418 | 1.55 | 3.95 | 3.58 |
| 14 | 11.0 | 0.563 | 0.264 | 0.173 | 0.0391 | 1.52 | 4.09 | 3.60 |
| 15 | 9.33 | 0.563 | 0.285 | 0.152 | 0.0391 | 1.49 | 3.97 | 3.63 |
| 16 | 6.54 | 0.481 | 0.267 | 0.252 | 0.0331 | 1.32 | 3.80 | 3.67 |
| 17 | 5.51 | 0.490 | 0.302 | 0.208 | 0.0339 | 1.25 | 3.68 | 3.75 |
| 18 | 6.46 | 0.566 | 0.279 | 0.156 | 0.0328 | 1.27 | 3.82 | 3.78 |
| 19 | 7.40 | 0.523 | 0.230 | 0.248 | 0.0307 | 1.32 | 4.02 | 3.86 |
| 20 | 10.0 | 0.611 | 0.227 | 0.162 | 0.0333 | 1.48 | 4.41 | 3.90 |
| 21 | 10.4 | 0.673 | 0.214 | 0.113 | 0.0362 | 1.49 | 4.49 | 3.96 |
| 22 | 12.0 | 0.679 | 0.158 | 0.163 | 0.0485 | 1.45 | 4.62 | 4.11 |
| 23 | 14.3 | 0.661 | 0.122 | 0.216 | 0.0500 | 1.52 | 4.67 | 4.20 |
| 24 | 17.9 | 0.633 | 0.0968 | 0.270 | 0.0397 | 1.60 | 4.71 | 4.28 |
| 25 | 28.0 | 0.703 | 0.0915 | 0.206 | 0.0313 | 1.87 | 4.83 | 4.37 |
| 26 | 37.7 | 0.687 | 0.0813 | 0.232 | 0.0297 | 2.00 | 4.94 | 4.44 |
| 27 | 33.5 | 0.691 | 0.0775 | 0.231 | 0.0327 | 1.94 | 4.90 | 4.53 |
| 28 | 27.4 | 0.660 | 0.0680 | 0.271 | 0.0359 | 1.83 | 4.85 | 4.62 |
| 29 | 47.1 | 0.639 | 0.0555 | 0.305 | 0.0253 | 2.07 | 4.96 | 4.67 |
| 30 | 59.2 | 0.600 | 0.0464 | 0.354 | 0.0245 | 2.14 | 4.98 | 4.72 |
| 31 | 55.6 | 0.593 | 0.0417 | 0.366 | 0.0324 | 2.08 | 4.86 | 4.77 |
| 32 | 35.5 | 0.612 | 0.0440 | 0.344 | 0.0359 | 1.84 | 4.89 | 4.92 |
| 33 | 26.0 | 0.506 | 0.0364 | 0.457 | 0.0358 | 1.67 | 4.49 | 4.98 |
| 34 | 12.7 | 0.215 | 0.0224 | 0.762 | 0.0971 | 1.13 | 4.07 | 4.96 |
| 35 | 24.3 | 0.232 | 0.0136 | 0.755 | 0.126 | 0.293 | 2.53 | 4.62 |

## h. Anomalies

- layer 2 alone costs 1.34 nats, 33.7 times the median layer
- the mask needs a scale of 0.867 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.505
- the probe took 2770 of 25800 seconds, over the 10% allowed
- layers whose output is more than half bypass: [1, 2]
