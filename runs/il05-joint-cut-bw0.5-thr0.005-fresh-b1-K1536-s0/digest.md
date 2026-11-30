# Digest: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K1536-s0

## a. Header

- run: il05-joint-cut-bw0.5-thr0.005-fresh-b1-K1536-s0
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s0
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: yes (active_count 1533 against K 1536, -0.2%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.55% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.557 against train_kl_window_mean 0.578 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.572 | 0.679 [-15.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.552 | 0.651 [-15.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.552 | 0.651 [-15.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1533 | 1536 | - | - |
| trained numbers (count) | 38673408 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 430: spike: one training batch at 2.05 nats against a mean of 1.02 before it
- step 1500: selection numbers at 90% of their final movement
- step 1650: spike: one training batch at 1.65 nats against a mean of 0.824 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2250: bypass matrix at 90% of its final norm
- step 2400: re-mixing matrix at 90% of its final change
- step 2650: spike: one training batch at 1.60 nats against a mean of 0.696 before it
- step 4650: active_count within 1% of K from here on
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.552 nats
- step 5000: multiplier within 1% of its final value (0.0479) from here on
- step 5000: kept set never stops changing (final rate 0.234 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.79 | - | 1470 | - | 0 | 0.694 | 0 | 0 |
| 10 | 3.78 | 4.14 | 1010 | 0 | 0.000861 | 0.556 | 0.125 | 0.0156 |
| 20 | 2.86 | 3.17 | 1190 | 0 | 0.00217 | 0.607 | 0.292 | 0.0292 |
| 40 | 1.86 | 1.95 | 1240 | 0 | 0.00601 | 0.544 | 0.648 | 0.0452 |
| 60 | 1.53 | 1.56 | 1270 | 0.0102 | 0.0108 | 0.525 | 0.988 | 0.0523 |
| 120 | 1.32 | 1.29 | 1580 | 0.182 | 0.0289 | 0.527 | 2.26 | 0.0690 |
| 220 | 1.06 | 1.07 | 1560 | 0.788 | 0.0472 | 0.517 | 3.49 | 0.0807 |
| 420 | 1.03 | 1.02 | 1580 | 0.826 | 0.103 | 0.525 | 5.86 | 0.100 |
| 800 | 1.08 | 1.05 | 1490 | 0.532 | 0.173 | 0.518 | 8.53 | 0.129 |
| 1450 | 0.814 | 0.842 | 1530 | 0.309 | 0.217 | 0.504 | 11.3 | 0.143 |
| 2700 | 0.677 | 0.704 | 1530 | 0.244 | 0.248 | 0.499 | 14.5 | 0.158 |
| 5000 | 0.552 | 0.553 | 1530 | 0.0479 | 0.243 | 0.476 | 15.5 | 0.163 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.500 | 0.299 | 0.201 | 0.162 | 0.247 | 2.55 | 2.36 |
| 1 | 42.4 | 0.410 | 0.395 | 0.195 | 0.0901 | 0.260 | 2.38 | 2.00 |
| 2 | 43.0 | 0.422 | 0.373 | 0.205 | 0.0692 | 0.292 | 2.36 | 2.29 |
| 3 | 34.8 | 0.522 | 0.346 | 0.132 | 0.0629 | 0.229 | 2.83 | 2.33 |
| 4 | 34.5 | 0.529 | 0.319 | 0.153 | 0.0548 | 0.204 | 2.88 | 2.33 |
| 5 | 31.3 | 0.502 | 0.312 | 0.186 | 0.0570 | 0.261 | 3.22 | 2.38 |
| 6 | 36.5 | 0.536 | 0.299 | 0.164 | 0.0499 | 0.228 | 3.32 | 2.45 |
| 7 | 40.3 | 0.528 | 0.291 | 0.181 | 0.0529 | 0.192 | 3.37 | 2.46 |
| 8 | 35.0 | 0.501 | 0.334 | 0.165 | 0.0493 | 0.248 | 3.45 | 2.47 |
| 9 | 32.4 | 0.523 | 0.339 | 0.138 | 0.0519 | 0.194 | 3.29 | 2.44 |
| 10 | 20.5 | 0.436 | 0.370 | 0.195 | 0.0494 | 0.217 | 2.92 | 2.47 |
| 11 | 24.7 | 0.514 | 0.366 | 0.121 | 0.0506 | 0.181 | 3.08 | 2.51 |
| 12 | 23.7 | 0.444 | 0.379 | 0.177 | 0.0462 | 0.188 | 3.19 | 2.58 |
| 13 | 38.0 | 0.508 | 0.349 | 0.142 | 0.0547 | 0.173 | 3.37 | 2.63 |
| 14 | 45.4 | 0.519 | 0.329 | 0.152 | 0.0500 | 0.167 | 3.31 | 2.68 |
| 15 | 64.2 | 0.537 | 0.261 | 0.202 | 0.0588 | 0.174 | 3.30 | 2.75 |
| 16 | 79.2 | 0.606 | 0.195 | 0.199 | 0.0574 | 0.161 | 3.39 | 2.86 |
| 17 | 60.4 | 0.587 | 0.221 | 0.192 | 0.0454 | 0.274 | 3.76 | 2.94 |
| 18 | 65.8 | 0.594 | 0.227 | 0.179 | 0.0443 | 0.285 | 3.83 | 2.98 |
| 19 | 94.9 | 0.599 | 0.168 | 0.233 | 0.0535 | 0.189 | 3.58 | 3.11 |
| 20 | 117 | 0.612 | 0.127 | 0.261 | 0.0475 | 0.195 | 3.49 | 3.14 |
| 21 | 114 | 0.551 | 0.118 | 0.331 | 0.0411 | 0.552 | 3.39 | 3.17 |
| 22 | 143 | 0.582 | 0.0936 | 0.324 | 0.0488 | 0.430 | 2.97 | 3.21 |
| 23 | 185 | 0.469 | 0.0354 | 0.496 | 0.0606 | 0.279 | 2.13 | 2.94 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.505
