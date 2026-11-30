# Digest: il05-topk-rcorr-fresh-b1-lr0.0001-K1536-s0

## a. Header

- run: il05-topk-rcorr-fresh-b1-lr0.0001-K1536-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 1536 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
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
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.84% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.655 against train_kl_window_mean 0.683 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.679 | 0.679 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.651 | 0.651 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.651 | 0.651 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1536 | 1536 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1850: output_share_from_bypass at 90% of its final value
- step 2350: bypass matrix at 90% of its final norm
- step 2500: re-mixing matrix at 90% of its final change
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.648 nats
- step 5000: kept set never stops changing (final rate 0.250 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.42 | - | 1540 | 1.00 | 0 | 0 |
| 10 | 3.31 | 3.90 | 1540 | 1.00 | 0.125 | 0.0139 |
| 20 | 2.73 | 2.89 | 1540 | 1.00 | 0.295 | 0.0278 |
| 40 | 2.01 | 2.01 | 1540 | 1.00 | 0.655 | 0.0453 |
| 60 | 1.66 | 1.67 | 1540 | 1.00 | 1.01 | 0.0521 |
| 120 | 1.53 | 1.51 | 1540 | 1.00 | 2.32 | 0.0717 |
| 220 | 1.27 | 1.23 | 1540 | 1.00 | 3.62 | 0.0858 |
| 420 | 1.22 | 1.16 | 1540 | 1.00 | 5.93 | 0.105 |
| 800 | 1.01 | 0.995 | 1540 | 1.00 | 8.18 | 0.121 |
| 1450 | 0.923 | 0.942 | 1540 | 1.00 | 11.4 | 0.142 |
| 2700 | 0.793 | 0.812 | 1540 | 1.00 | 14.8 | 0.164 |
| 5000 | 0.651 | 0.653 | 1540 | 1.00 | 16.1 | 0.173 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.494 | 0.285 | 0.221 | 0.245 | 1.99 | 2.02 |
| 1 | 64.0 | 0.416 | 0.380 | 0.204 | 0.0834 | 2.11 | 1.85 |
| 2 | 64.0 | 0.416 | 0.382 | 0.202 | 0.0815 | 2.49 | 2.44 |
| 3 | 64.0 | 0.527 | 0.344 | 0.129 | 0.0595 | 2.89 | 2.39 |
| 4 | 64.0 | 0.538 | 0.313 | 0.149 | 0.0521 | 2.97 | 2.37 |
| 5 | 64.0 | 0.512 | 0.307 | 0.181 | 0.0496 | 3.22 | 2.39 |
| 6 | 64.0 | 0.545 | 0.295 | 0.160 | 0.0466 | 3.26 | 2.46 |
| 7 | 64.0 | 0.537 | 0.285 | 0.178 | 0.0437 | 3.27 | 2.48 |
| 8 | 64.0 | 0.522 | 0.320 | 0.158 | 0.0434 | 3.34 | 2.49 |
| 9 | 64.0 | 0.554 | 0.320 | 0.126 | 0.0442 | 3.22 | 2.46 |
| 10 | 64.0 | 0.497 | 0.336 | 0.167 | 0.0388 | 2.98 | 2.49 |
| 11 | 64.0 | 0.564 | 0.332 | 0.104 | 0.0433 | 3.17 | 2.53 |
| 12 | 64.0 | 0.490 | 0.356 | 0.155 | 0.0384 | 3.26 | 2.60 |
| 13 | 64.0 | 0.531 | 0.339 | 0.130 | 0.0472 | 3.40 | 2.66 |
| 14 | 64.0 | 0.534 | 0.322 | 0.143 | 0.0442 | 3.36 | 2.72 |
| 15 | 64.0 | 0.531 | 0.270 | 0.199 | 0.0552 | 3.34 | 2.81 |
| 16 | 64.0 | 0.598 | 0.202 | 0.200 | 0.0566 | 3.55 | 2.93 |
| 17 | 64.0 | 0.584 | 0.223 | 0.193 | 0.0410 | 4.04 | 3.00 |
| 18 | 64.0 | 0.586 | 0.234 | 0.180 | 0.0427 | 3.99 | 3.09 |
| 19 | 64.0 | 0.573 | 0.188 | 0.239 | 0.0609 | 4.00 | 3.30 |
| 20 | 64.0 | 0.575 | 0.152 | 0.273 | 0.0591 | 4.09 | 3.46 |
| 21 | 64.0 | 0.512 | 0.142 | 0.346 | 0.0596 | 4.02 | 3.65 |
| 22 | 64.0 | 0.527 | 0.129 | 0.344 | 0.0903 | 3.36 | 3.84 |
| 23 | 64.0 | 0.478 | 0.0436 | 0.479 | 0.147 | 2.42 | 3.58 |

## h. Anomalies

- none flagged
