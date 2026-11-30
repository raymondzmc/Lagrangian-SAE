# Digest: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K1536-s42

## a. Header

- run: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K1536-s42
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 64 neurons a layer is 1.32% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 1536.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - trainable.mask.initial_active: 1792.0 -> 1536.0

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: no (active_count 1555 against K 1536, +1.2%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.78% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.621 against train_kl_window_mean 0.642 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.645 | 0.699 [-7.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.611 | 0.671 [-8.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.613 | 0.671 [-8.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1555 | 1536 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1950: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 4500: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.613 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.277 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.85 | - | 1500 | 0.694 | 0 | 0 |
| 10 | 3.69 | 4.01 | 1120 | 0.603 | 0.124 | 0.0149 |
| 20 | 2.73 | 2.99 | 1250 | 0.631 | 0.295 | 0.0299 |
| 40 | 1.83 | 1.89 | 1510 | 0.683 | 0.663 | 0.0442 |
| 60 | 1.52 | 1.56 | 1450 | 0.699 | 1.03 | 0.0521 |
| 120 | 1.33 | 1.33 | 1670 | 0.715 | 2.32 | 0.0693 |
| 220 | 1.65 | 1.72 | 1660 | 0.719 | 4.13 | 0.0945 |
| 420 | 1.20 | 1.19 | 1580 | 0.735 | 5.97 | 0.111 |
| 800 | 1.04 | 1.03 | 1540 | 0.727 | 8.27 | 0.128 |
| 1450 | 0.911 | 0.912 | 1540 | 0.725 | 11.2 | 0.145 |
| 2700 | 0.765 | 0.782 | 1530 | 0.717 | 14.4 | 0.165 |
| 5000 | 0.613 | 0.647 | 1550 | 0.704 | 15.7 | 0.173 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 63.2 | 0.528 | 0.243 | 0.229 | 0.703 | 1.49 | 1.44 |
| 1 | 67.4 | 0.407 | 0.379 | 0.215 | 0.157 | 1.77 | 1.52 |
| 2 | 69.1 | 0.402 | 0.393 | 0.205 | 0.0665 | 2.29 | 2.33 |
| 3 | 66.9 | 0.517 | 0.352 | 0.131 | 0.0554 | 2.81 | 2.33 |
| 4 | 65.5 | 0.537 | 0.311 | 0.152 | 0.0480 | 2.90 | 2.28 |
| 5 | 65.4 | 0.513 | 0.306 | 0.182 | 0.0461 | 3.14 | 2.31 |
| 6 | 63.6 | 0.544 | 0.294 | 0.161 | 0.0461 | 3.21 | 2.36 |
| 7 | 63.1 | 0.534 | 0.287 | 0.179 | 0.0464 | 3.23 | 2.39 |
| 8 | 63.8 | 0.523 | 0.317 | 0.160 | 0.0431 | 3.34 | 2.39 |
| 9 | 64.3 | 0.554 | 0.319 | 0.128 | 0.0432 | 3.23 | 2.36 |
| 10 | 65.8 | 0.498 | 0.333 | 0.169 | 0.0393 | 2.93 | 2.38 |
| 11 | 65.0 | 0.566 | 0.329 | 0.104 | 0.0455 | 3.12 | 2.42 |
| 12 | 65.3 | 0.491 | 0.352 | 0.157 | 0.0410 | 3.21 | 2.49 |
| 13 | 65.3 | 0.533 | 0.334 | 0.133 | 0.0478 | 3.37 | 2.56 |
| 14 | 64.1 | 0.532 | 0.320 | 0.148 | 0.0485 | 3.33 | 2.62 |
| 15 | 64.9 | 0.531 | 0.267 | 0.202 | 0.0595 | 3.30 | 2.71 |
| 16 | 64.6 | 0.600 | 0.200 | 0.201 | 0.0604 | 3.48 | 2.83 |
| 17 | 63.0 | 0.584 | 0.220 | 0.195 | 0.0456 | 3.95 | 2.92 |
| 18 | 63.2 | 0.587 | 0.232 | 0.181 | 0.0486 | 4.04 | 3.02 |
| 19 | 63.4 | 0.572 | 0.187 | 0.240 | 0.0675 | 3.89 | 3.24 |
| 20 | 63.0 | 0.576 | 0.151 | 0.273 | 0.0651 | 3.89 | 3.39 |
| 21 | 64.7 | 0.517 | 0.139 | 0.344 | 0.0551 | 3.78 | 3.59 |
| 22 | 65.3 | 0.523 | 0.127 | 0.350 | 0.0870 | 3.31 | 3.78 |
| 23 | 64.8 | 0.455 | 0.0459 | 0.499 | 0.175 | 2.36 | 3.54 |

## h. Anomalies

- layer 0 alone costs 0.703 nats, 14.5 times the median layer
