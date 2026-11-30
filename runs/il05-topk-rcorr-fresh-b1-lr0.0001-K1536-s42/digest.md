# Digest: il05-topk-rcorr-fresh-b1-lr0.0001-K1536-s42

## a. Header

- run: il05-topk-rcorr-fresh-b1-lr0.0001-K1536-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 64 neurons a layer is 1.32% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 1536.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ...

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 1536 against K 1536, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.04% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.679 against train_kl_window_mean 0.696 over the last 10% of steps (-2.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.699 | 0.699 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.671 | 0.671 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.671 | 0.671 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1536 | 1536 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 2.39 nats against a mean of 1.11 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2350: bypass matrix at 90% of its final norm
- step 2450: re-mixing matrix at 90% of its final change
- step 2950: spike: one training batch at 2.02 nats against a mean of 0.840 before it
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.671 nats
- step 5000: kept set never stops changing (final rate 0.246 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.51 | - | 1540 | 1.00 | 0 | 0 |
| 10 | 3.25 | 3.73 | 1540 | 1.00 | 0.124 | 0.0137 |
| 20 | 2.63 | 2.82 | 1540 | 1.00 | 0.295 | 0.0280 |
| 40 | 1.91 | 1.95 | 1540 | 1.00 | 0.656 | 0.0434 |
| 60 | 1.65 | 1.67 | 1540 | 1.00 | 1.06 | 0.0525 |
| 120 | 1.45 | 1.38 | 1540 | 1.00 | 2.22 | 0.0685 |
| 220 | 1.27 | 1.23 | 1540 | 1.00 | 3.63 | 0.0845 |
| 420 | 1.21 | 1.17 | 1540 | 1.00 | 5.85 | 0.107 |
| 800 | 1.02 | 1.08 | 1540 | 1.00 | 8.44 | 0.125 |
| 1450 | 1.01 | 1.04 | 1540 | 1.00 | 11.9 | 0.151 |
| 2700 | 0.848 | 0.873 | 1540 | 1.00 | 15.1 | 0.172 |
| 5000 | 0.671 | 0.704 | 1540 | 1.00 | 16.3 | 0.178 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.427 | 0.376 | 0.197 | 0.383 | 2.95 | 2.99 |
| 1 | 64.0 | 0.351 | 0.485 | 0.164 | 0.112 | 2.91 | 2.30 |
| 2 | 64.0 | 0.385 | 0.419 | 0.196 | 0.0890 | 2.18 | 2.23 |
| 3 | 64.0 | 0.553 | 0.329 | 0.118 | 0.0647 | 2.83 | 2.32 |
| 4 | 64.0 | 0.535 | 0.315 | 0.149 | 0.0529 | 2.90 | 2.30 |
| 5 | 64.0 | 0.513 | 0.307 | 0.179 | 0.0492 | 3.18 | 2.34 |
| 6 | 64.0 | 0.546 | 0.295 | 0.159 | 0.0470 | 3.24 | 2.40 |
| 7 | 64.0 | 0.537 | 0.286 | 0.177 | 0.0447 | 3.26 | 2.43 |
| 8 | 64.0 | 0.528 | 0.316 | 0.157 | 0.0423 | 3.36 | 2.43 |
| 9 | 64.0 | 0.559 | 0.316 | 0.125 | 0.0408 | 3.25 | 2.41 |
| 10 | 64.0 | 0.503 | 0.330 | 0.167 | 0.0385 | 2.96 | 2.43 |
| 11 | 64.0 | 0.570 | 0.327 | 0.103 | 0.0437 | 3.13 | 2.47 |
| 12 | 64.0 | 0.493 | 0.353 | 0.154 | 0.0394 | 3.19 | 2.54 |
| 13 | 64.0 | 0.534 | 0.335 | 0.131 | 0.0478 | 3.38 | 2.61 |
| 14 | 64.0 | 0.534 | 0.320 | 0.146 | 0.0460 | 3.35 | 2.66 |
| 15 | 64.0 | 0.533 | 0.266 | 0.201 | 0.0570 | 3.33 | 2.74 |
| 16 | 64.0 | 0.600 | 0.200 | 0.200 | 0.0568 | 3.53 | 2.85 |
| 17 | 64.0 | 0.584 | 0.222 | 0.194 | 0.0412 | 4.02 | 2.96 |
| 18 | 64.0 | 0.588 | 0.232 | 0.179 | 0.0440 | 4.14 | 3.05 |
| 19 | 64.0 | 0.577 | 0.186 | 0.237 | 0.0608 | 4.06 | 3.25 |
| 20 | 64.0 | 0.577 | 0.151 | 0.272 | 0.0594 | 4.11 | 3.45 |
| 21 | 64.0 | 0.521 | 0.140 | 0.339 | 0.0594 | 4.00 | 3.67 |
| 22 | 64.0 | 0.526 | 0.128 | 0.346 | 0.0914 | 3.41 | 3.85 |
| 23 | 64.0 | 0.475 | 0.0440 | 0.481 | 0.150 | 2.43 | 3.59 |

## h. Anomalies

- layer 0 alone costs 0.383 nats, 7.24 times the median layer
