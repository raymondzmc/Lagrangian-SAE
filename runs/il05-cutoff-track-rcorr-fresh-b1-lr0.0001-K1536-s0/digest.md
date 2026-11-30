# Digest: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K1536-s0

## a. Header

- run: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K1536-s0
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: no (active_count 1558 against K 1536, +1.5%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.633 against train_kl_window_mean 0.656 over the last 10% of steps (-3.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.653 | 0.679 [-3.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.630 | 0.651 [-3.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.633 | 0.651 [-2.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1558 | 1536 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1500: spike: one training batch at 2.12 nats against a mean of 0.917 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.74 nats against a mean of 0.819 before it
- step 4850: best validation_kl on the probe batch: 0.629 nats
- step 4900: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.278 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.79 | - | 1470 | 0.694 | 0 | 0 |
| 10 | 3.74 | 4.11 | 1080 | 0.593 | 0.125 | 0.0154 |
| 20 | 2.76 | 3.07 | 1390 | 0.658 | 0.295 | 0.0287 |
| 40 | 1.85 | 1.91 | 1390 | 0.668 | 0.666 | 0.0450 |
| 60 | 1.53 | 1.61 | 1490 | 0.697 | 1.05 | 0.0527 |
| 120 | 1.49 | 1.55 | 1590 | 0.738 | 2.68 | 0.0786 |
| 220 | 1.37 | 1.32 | 1570 | 0.740 | 4.14 | 0.0982 |
| 420 | 1.26 | 1.20 | 1530 | 0.736 | 5.87 | 0.113 |
| 800 | 1.05 | 1.03 | 1520 | 0.730 | 8.13 | 0.129 |
| 1450 | 0.881 | 0.917 | 1540 | 0.725 | 11.0 | 0.145 |
| 2700 | 0.802 | 0.809 | 1520 | 0.723 | 14.3 | 0.166 |
| 5000 | 0.633 | 0.629 | 1560 | 0.706 | 15.5 | 0.173 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 65.6 | 0.487 | 0.301 | 0.213 | 0.240 | 2.12 | 2.04 |
| 1 | 68.8 | 0.376 | 0.435 | 0.189 | 0.163 | 2.16 | 1.84 |
| 2 | 67.3 | 0.404 | 0.394 | 0.202 | 0.0676 | 2.12 | 2.13 |
| 3 | 66.0 | 0.525 | 0.342 | 0.133 | 0.0589 | 2.72 | 2.20 |
| 4 | 67.1 | 0.541 | 0.305 | 0.154 | 0.0463 | 2.78 | 2.20 |
| 5 | 65.6 | 0.514 | 0.301 | 0.185 | 0.0459 | 3.06 | 2.27 |
| 6 | 64.7 | 0.548 | 0.290 | 0.162 | 0.0468 | 3.12 | 2.33 |
| 7 | 63.5 | 0.539 | 0.282 | 0.180 | 0.0460 | 3.18 | 2.36 |
| 8 | 63.2 | 0.522 | 0.317 | 0.161 | 0.0442 | 3.25 | 2.37 |
| 9 | 63.8 | 0.554 | 0.319 | 0.127 | 0.0445 | 3.13 | 2.35 |
| 10 | 64.5 | 0.500 | 0.331 | 0.169 | 0.0407 | 2.82 | 2.38 |
| 11 | 64.6 | 0.570 | 0.325 | 0.104 | 0.0445 | 3.06 | 2.42 |
| 12 | 65.3 | 0.492 | 0.351 | 0.158 | 0.0412 | 3.09 | 2.49 |
| 13 | 64.7 | 0.534 | 0.335 | 0.132 | 0.0542 | 3.26 | 2.55 |
| 14 | 63.7 | 0.534 | 0.320 | 0.146 | 0.0483 | 3.29 | 2.61 |
| 15 | 64.3 | 0.532 | 0.266 | 0.202 | 0.0592 | 3.25 | 2.69 |
| 16 | 64.3 | 0.598 | 0.198 | 0.204 | 0.0606 | 3.41 | 2.78 |
| 17 | 62.5 | 0.583 | 0.221 | 0.196 | 0.0462 | 3.92 | 2.92 |
| 18 | 62.7 | 0.586 | 0.230 | 0.184 | 0.0484 | 3.98 | 3.00 |
| 19 | 63.5 | 0.571 | 0.186 | 0.243 | 0.0692 | 3.87 | 3.20 |
| 20 | 63.9 | 0.577 | 0.149 | 0.274 | 0.0644 | 3.88 | 3.35 |
| 21 | 66.1 | 0.517 | 0.139 | 0.344 | 0.0554 | 3.84 | 3.55 |
| 22 | 66.7 | 0.527 | 0.127 | 0.346 | 0.0857 | 3.25 | 3.73 |
| 23 | 65.8 | 0.464 | 0.0444 | 0.491 | 0.176 | 2.33 | 3.48 |

## h. Anomalies

- none flagged
