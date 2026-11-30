# Digest: il05-topk-rcorr-fresh-b1-lr0.0001-K3072-s42

## a. Header

- run: il05-topk-rcorr-fresh-b1-lr0.0001-K3072-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 3072 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 128 neurons a layer is 2.63% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 3584.0 -> 3072.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - trainable.mask.k: [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1... -> [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1...

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 3072 against K 3072, +0.0%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.23% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.513 against train_kl_window_mean 0.516 over the last 10% of steps (-0.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.518 | 0.518 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.504 | 0.504 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.504 | 0.504 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3072 | 3072 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 800: spike: one training batch at 2.04 nats against a mean of 0.845 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2350: bypass matrix at 90% of its final norm
- step 2400: re-mixing matrix at 90% of its final change
- step 3050: spike: one training batch at 1.53 nats against a mean of 0.602 before it
- step 3300: spike: one training batch at 1.57 nats against a mean of 0.595 before it
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.504 nats
- step 5000: kept set never stops changing (final rate 0.261 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.30 | - | 3070 | 1.00 | 0 | 0 |
| 10 | 2.34 | 2.67 | 3070 | 1.00 | 0.123 | 0.0109 |
| 20 | 1.83 | 1.96 | 3070 | 1.00 | 0.300 | 0.0246 |
| 40 | 1.35 | 1.39 | 3070 | 1.00 | 0.643 | 0.0367 |
| 60 | 1.17 | 1.18 | 3070 | 1.00 | 0.974 | 0.0443 |
| 120 | 1.08 | 1.04 | 3070 | 1.00 | 2.20 | 0.0604 |
| 220 | 1.06 | 1.07 | 3070 | 1.00 | 4.08 | 0.0835 |
| 420 | 0.989 | 0.972 | 3070 | 1.00 | 5.82 | 0.0989 |
| 800 | 0.854 | 0.871 | 3070 | 1.00 | 8.44 | 0.116 |
| 1450 | 0.739 | 0.764 | 3070 | 1.00 | 11.5 | 0.136 |
| 2700 | 0.613 | 0.641 | 3070 | 1.00 | 14.5 | 0.152 |
| 5000 | 0.504 | 0.520 | 3070 | 1.00 | 15.5 | 0.158 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.507 | 0.285 | 0.208 | 0.147 | 2.36 | 2.33 |
| 1 | 128 | 0.467 | 0.343 | 0.190 | 0.0718 | 2.49 | 2.02 |
| 2 | 128 | 0.477 | 0.325 | 0.198 | 0.0709 | 2.47 | 2.25 |
| 3 | 128 | 0.569 | 0.308 | 0.123 | 0.0528 | 2.84 | 2.30 |
| 4 | 128 | 0.572 | 0.286 | 0.143 | 0.0436 | 2.83 | 2.32 |
| 5 | 128 | 0.537 | 0.290 | 0.174 | 0.0436 | 3.12 | 2.38 |
| 6 | 128 | 0.572 | 0.276 | 0.151 | 0.0382 | 3.14 | 2.46 |
| 7 | 128 | 0.565 | 0.266 | 0.169 | 0.0378 | 3.09 | 2.48 |
| 8 | 128 | 0.558 | 0.294 | 0.148 | 0.0349 | 3.20 | 2.48 |
| 9 | 128 | 0.593 | 0.291 | 0.116 | 0.0352 | 3.14 | 2.46 |
| 10 | 128 | 0.541 | 0.305 | 0.154 | 0.0326 | 2.98 | 2.48 |
| 11 | 128 | 0.603 | 0.300 | 0.0966 | 0.0366 | 3.12 | 2.54 |
| 12 | 128 | 0.530 | 0.326 | 0.144 | 0.0341 | 3.20 | 2.63 |
| 13 | 128 | 0.572 | 0.307 | 0.121 | 0.0386 | 3.32 | 2.72 |
| 14 | 128 | 0.567 | 0.298 | 0.136 | 0.0391 | 3.30 | 2.81 |
| 15 | 128 | 0.562 | 0.246 | 0.192 | 0.0460 | 3.28 | 2.90 |
| 16 | 128 | 0.620 | 0.187 | 0.193 | 0.0443 | 3.37 | 2.98 |
| 17 | 128 | 0.606 | 0.205 | 0.189 | 0.0326 | 3.77 | 3.00 |
| 18 | 128 | 0.615 | 0.213 | 0.172 | 0.0335 | 3.83 | 3.03 |
| 19 | 128 | 0.610 | 0.165 | 0.224 | 0.0440 | 3.67 | 3.20 |
| 20 | 128 | 0.613 | 0.130 | 0.257 | 0.0414 | 3.69 | 3.27 |
| 21 | 128 | 0.550 | 0.124 | 0.327 | 0.0418 | 3.65 | 3.38 |
| 22 | 128 | 0.569 | 0.103 | 0.327 | 0.0609 | 3.26 | 3.48 |
| 23 | 128 | 0.482 | 0.0397 | 0.478 | 0.0872 | 2.32 | 3.19 |

## h. Anomalies

- none flagged
