# Digest: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K1536-s1

## a. Header

- run: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K1536-s1
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s1
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: yes (active_count 1545 against K 1536, +0.6%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.92% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.594 against train_kl_window_mean 0.602 over the last 10% of steps (-1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.597 | 0.709 [-15.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.597 | 0.675 [-11.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.594 | 0.675 [-12.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1545 | 1536 | - | - |
| trained numbers (count) | 38673408 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 550: spike: one training batch at 2.43 nats against a mean of 1.02 before it
- step 1450: selection numbers at 90% of their final movement
- step 1600: output_share_from_bypass at 90% of its final value
- step 2300: bypass matrix at 90% of its final norm
- step 2350: spike: one training batch at 1.91 nats against a mean of 0.793 before it
- step 2450: re-mixing matrix at 90% of its final change
- step 3300: spike: one training batch at 2.35 nats against a mean of 0.702 before it
- step 4550: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: best validation_kl on the probe batch: 0.584 nats
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0867) from here on
- step 5000: kept set never stops changing (final rate 0.252 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.77 | - | 1450 | - | 0 | 0.695 | 0 | 0 |
| 10 | 3.81 | 4.31 | 1000 | 0 | 0.000853 | 0.557 | 0.116 | 0.0145 |
| 20 | 2.90 | 3.17 | 1150 | 0.0158 | 0.00209 | 0.602 | 0.272 | 0.0283 |
| 40 | 1.91 | 1.92 | 1260 | 0.0408 | 0.00566 | 0.550 | 0.599 | 0.0445 |
| 60 | 1.57 | 1.56 | 1290 | 0.0403 | 0.0102 | 0.525 | 0.913 | 0.0516 |
| 120 | 1.20 | 1.28 | 1540 | 0.0276 | 0.0281 | 0.508 | 2.02 | 0.0671 |
| 220 | 1.02 | 1.08 | 1570 | 0.681 | 0.0429 | 0.508 | 3.26 | 0.0779 |
| 420 | 1.00 | 1.06 | 1560 | 0.947 | 0.0982 | 0.525 | 5.34 | 0.0961 |
| 800 | 0.876 | 0.888 | 1550 | 0.521 | 0.152 | 0.513 | 8.08 | 0.117 |
| 1450 | 0.895 | 0.980 | 1560 | 0.371 | 0.217 | 0.504 | 11.3 | 0.145 |
| 2700 | 0.725 | 0.696 | 1520 | 0.130 | 0.246 | 0.495 | 14.3 | 0.162 |
| 5000 | 0.594 | 0.605 | 1550 | 0.0867 | 0.239 | 0.473 | 15.4 | 0.166 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 139 | 0.482 | 0.331 | 0.187 | 0.253 | 0.273 | 2.77 | 2.53 |
| 1 | 44.5 | 0.347 | 0.496 | 0.157 | 0.605 | 0.265 | 2.63 | 2.17 |
| 2 | 40.2 | 0.386 | 0.426 | 0.188 | 0.0810 | 0.259 | 2.24 | 2.27 |
| 3 | 32.9 | 0.562 | 0.318 | 0.120 | 0.0685 | 0.232 | 2.78 | 2.34 |
| 4 | 32.6 | 0.522 | 0.325 | 0.152 | 0.0585 | 0.196 | 2.90 | 2.32 |
| 5 | 30.9 | 0.497 | 0.314 | 0.189 | 0.0577 | 0.255 | 3.16 | 2.35 |
| 6 | 36.2 | 0.532 | 0.301 | 0.166 | 0.0547 | 0.224 | 3.31 | 2.42 |
| 7 | 40.3 | 0.529 | 0.291 | 0.180 | 0.0547 | 0.187 | 3.37 | 2.43 |
| 8 | 36.0 | 0.502 | 0.330 | 0.167 | 0.0515 | 0.242 | 3.41 | 2.44 |
| 9 | 33.4 | 0.528 | 0.336 | 0.136 | 0.0547 | 0.191 | 3.25 | 2.41 |
| 10 | 20.8 | 0.439 | 0.367 | 0.194 | 0.0494 | 0.211 | 2.87 | 2.44 |
| 11 | 26.1 | 0.524 | 0.358 | 0.118 | 0.0518 | 0.180 | 3.00 | 2.48 |
| 12 | 24.2 | 0.446 | 0.378 | 0.176 | 0.0470 | 0.185 | 3.10 | 2.54 |
| 13 | 37.9 | 0.506 | 0.351 | 0.143 | 0.0577 | 0.175 | 3.31 | 2.59 |
| 14 | 45.4 | 0.515 | 0.331 | 0.154 | 0.0508 | 0.165 | 3.29 | 2.64 |
| 15 | 64.8 | 0.537 | 0.262 | 0.201 | 0.0600 | 0.172 | 3.27 | 2.71 |
| 16 | 79.1 | 0.607 | 0.195 | 0.198 | 0.0571 | 0.161 | 3.31 | 2.80 |
| 17 | 60.2 | 0.584 | 0.219 | 0.197 | 0.0448 | 0.260 | 3.61 | 2.84 |
| 18 | 65.3 | 0.591 | 0.229 | 0.180 | 0.0438 | 0.276 | 3.63 | 2.92 |
| 19 | 94.2 | 0.603 | 0.167 | 0.231 | 0.0526 | 0.188 | 3.58 | 3.03 |
| 20 | 116 | 0.613 | 0.127 | 0.260 | 0.0475 | 0.194 | 3.49 | 3.06 |
| 21 | 114 | 0.562 | 0.113 | 0.324 | 0.0415 | 0.549 | 3.38 | 3.11 |
| 22 | 144 | 0.585 | 0.0909 | 0.324 | 0.0498 | 0.426 | 2.97 | 3.17 |
| 23 | 188 | 0.466 | 0.0343 | 0.500 | 0.0633 | 0.280 | 2.15 | 2.90 |

## h. Anomalies

- layer 1 alone costs 0.605 nats, 11.1 times the median layer
- selection gradient is near noise at the end: half-batch sign agreement 0.504
