# Digest: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K1536-s42

## a. Header

- run: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K1536-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 64 neurons a layer is 1.32% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 1536.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 1536.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 1536.0

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 1528 against K 1536, -0.5%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.04% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.566 against train_kl_window_mean 0.570 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.572 | 0.699 [-18.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.563 | 0.671 [-16.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.562 | 0.671 [-16.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1528 | 1536 | - | - |
| trained numbers (count) | 38673408 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1250: spike: one training batch at 1.66 nats against a mean of 0.796 before it
- step 1750: selection numbers at 90% of their final movement
- step 2100: output_share_from_bypass at 90% of its final value
- step 2100: spike: one training batch at 1.70 nats against a mean of 0.719 before it
- step 2400: bypass matrix at 90% of its final norm
- step 2500: re-mixing matrix at 90% of its final change
- step 3050: spike: one training batch at 1.42 nats against a mean of 0.671 before it
- step 3200: active_count within 1% of K from here on
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.558 nats
- step 5000: multiplier within 1% of its final value (0.0663) from here on
- step 5000: kept set never stops changing (final rate 0.241 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.85 | - | 1500 | - | 0 | 0.694 | 0 | 0 |
| 10 | 3.74 | 4.03 | 1050 | 0.00760 | 0.000862 | 0.571 | 0.123 | 0.0149 |
| 20 | 2.86 | 3.10 | 1080 | 0 | 0.00225 | 0.568 | 0.293 | 0.0304 |
| 40 | 1.95 | 2.00 | 1230 | 0 | 0.00608 | 0.549 | 0.652 | 0.0461 |
| 60 | 1.54 | 1.59 | 1280 | 0 | 0.0109 | 0.531 | 0.987 | 0.0524 |
| 120 | 1.33 | 1.25 | 1660 | 0.149 | 0.0298 | 0.525 | 2.23 | 0.0681 |
| 220 | 1.09 | 1.09 | 1580 | 0.804 | 0.0476 | 0.514 | 3.52 | 0.0811 |
| 420 | 1.12 | 1.07 | 1570 | 1.19 | 0.124 | 0.536 | 5.71 | 0.104 |
| 800 | 0.891 | 0.902 | 1540 | 0.498 | 0.167 | 0.508 | 7.86 | 0.118 |
| 1450 | 0.761 | 0.777 | 1550 | 0.306 | 0.208 | 0.505 | 10.7 | 0.133 |
| 2700 | 0.705 | 0.724 | 1520 | 0.228 | 0.254 | 0.496 | 14.2 | 0.158 |
| 5000 | 0.562 | 0.574 | 1530 | 0.0663 | 0.248 | 0.479 | 15.3 | 0.164 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 133 | 0.517 | 0.281 | 0.202 | 0.645 | 0.256 | 2.31 | 2.15 |
| 1 | 45.5 | 0.409 | 0.415 | 0.176 | 1.75 | 0.265 | 2.63 | 2.19 |
| 2 | 46.1 | 0.429 | 0.382 | 0.189 | 0.0765 | 0.295 | 2.48 | 2.29 |
| 3 | 34.3 | 0.504 | 0.365 | 0.130 | 0.0622 | 0.234 | 2.84 | 2.31 |
| 4 | 33.1 | 0.515 | 0.329 | 0.157 | 0.0594 | 0.210 | 2.91 | 2.26 |
| 5 | 32.0 | 0.504 | 0.314 | 0.182 | 0.0545 | 0.275 | 3.13 | 2.31 |
| 6 | 36.8 | 0.538 | 0.298 | 0.163 | 0.0500 | 0.246 | 3.30 | 2.36 |
| 7 | 40.4 | 0.533 | 0.287 | 0.180 | 0.0513 | 0.198 | 3.29 | 2.36 |
| 8 | 35.3 | 0.508 | 0.327 | 0.165 | 0.0495 | 0.256 | 3.42 | 2.36 |
| 9 | 33.3 | 0.532 | 0.330 | 0.138 | 0.0524 | 0.199 | 3.24 | 2.34 |
| 10 | 20.4 | 0.441 | 0.364 | 0.195 | 0.0460 | 0.216 | 2.83 | 2.37 |
| 11 | 25.4 | 0.523 | 0.357 | 0.120 | 0.0515 | 0.181 | 2.97 | 2.41 |
| 12 | 23.2 | 0.447 | 0.374 | 0.180 | 0.0460 | 0.188 | 3.06 | 2.47 |
| 13 | 37.4 | 0.510 | 0.344 | 0.146 | 0.0548 | 0.176 | 3.29 | 2.53 |
| 14 | 43.8 | 0.517 | 0.328 | 0.155 | 0.0503 | 0.167 | 3.25 | 2.58 |
| 15 | 63.3 | 0.538 | 0.259 | 0.203 | 0.0585 | 0.169 | 3.26 | 2.66 |
| 16 | 78.0 | 0.609 | 0.190 | 0.200 | 0.0573 | 0.158 | 3.26 | 2.74 |
| 17 | 59.7 | 0.587 | 0.220 | 0.193 | 0.0450 | 0.287 | 3.70 | 2.87 |
| 18 | 64.6 | 0.594 | 0.228 | 0.179 | 0.0445 | 0.297 | 3.84 | 2.94 |
| 19 | 92.7 | 0.601 | 0.169 | 0.230 | 0.0539 | 0.198 | 3.59 | 3.09 |
| 20 | 114 | 0.612 | 0.129 | 0.259 | 0.0480 | 0.196 | 3.48 | 3.13 |
| 21 | 113 | 0.551 | 0.118 | 0.331 | 0.0404 | 0.571 | 3.31 | 3.18 |
| 22 | 141 | 0.580 | 0.0931 | 0.327 | 0.0496 | 0.428 | 2.98 | 3.21 |
| 23 | 183 | 0.464 | 0.0357 | 0.500 | 0.0652 | 0.274 | 2.13 | 2.93 |

## h. Anomalies

- layer 1 alone costs 1.75 nats, 33.3 times the median layer
- selection gradient is near noise at the end: half-batch sign agreement 0.502
