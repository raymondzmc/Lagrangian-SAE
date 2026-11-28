# Digest: il06-topk-rcorr-lr0.0001-K896-s42

## a. Header

- run: il06-topk-rcorr-lr0.0001-K896-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 32 neurons a layer (K = 896) in place of 64
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, ...

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B6: the baseline at each new count, to set beside the correction with no neuron kept (1.56 nats). The bypass lead stays closed only where the gap is large.

**Predictions**

- validation KL far below 1.56 at every count; the smallest gap at 32 a layer, where it is expected near the 1% baseline's 0.557
- the rate 1e-4 is not tuned at this count: the number is a reference for the gap, not a tuned baseline

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.64% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.550 against train_kl_window_mean 0.556 over the last 10% of steps (-1.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.549 | 0.435 [+26.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.551 | 0.429 [+28.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.551 | 0.429 [+28.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2300: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 4550: best validation_kl on the probe batch: 0.546 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.240 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.98 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.11 | 3.34 | 896 | 1.00 | 0.164 | 0.00415 |
| 20 | 2.45 | 2.62 | 896 | 1.00 | 0.436 | 0.00999 |
| 40 | 1.45 | 1.55 | 896 | 1.00 | 0.927 | 0.0190 |
| 60 | 1.21 | 1.31 | 896 | 1.00 | 1.32 | 0.0221 |
| 120 | 1.01 | 1.01 | 896 | 1.00 | 2.62 | 0.0287 |
| 220 | 0.885 | 0.909 | 896 | 1.00 | 4.26 | 0.0348 |
| 420 | 0.834 | 0.803 | 896 | 1.00 | 6.65 | 0.0429 |
| 800 | 0.779 | 0.784 | 896 | 1.00 | 10.5 | 0.0550 |
| 1450 | 0.713 | 0.706 | 896 | 1.00 | 14.3 | 0.0647 |
| 2700 | 0.636 | 0.632 | 896 | 1.00 | 18.0 | 0.0754 |
| 5000 | 0.551 | 0.568 | 896 | 1.00 | 19.5 | 0.0808 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.420 | 0.384 | 0.196 | 0.133 | 2.71 | 2.35 |
| 1 | 32.0 | 0.402 | 0.333 | 0.265 | 0.165 | 2.80 | 2.22 |
| 2 | 32.0 | 0.442 | 0.337 | 0.220 | 0.0936 | 2.98 | 2.50 |
| 3 | 32.0 | 0.517 | 0.270 | 0.213 | 0.0819 | 3.28 | 2.62 |
| 4 | 32.0 | 0.581 | 0.265 | 0.154 | 0.0721 | 3.35 | 2.62 |
| 5 | 32.0 | 0.576 | 0.267 | 0.156 | 0.0649 | 3.32 | 2.55 |
| 6 | 32.0 | 0.635 | 0.256 | 0.109 | 0.0622 | 3.48 | 2.61 |
| 7 | 32.0 | 0.620 | 0.245 | 0.135 | 0.0452 | 3.44 | 2.64 |
| 8 | 32.0 | 0.614 | 0.248 | 0.138 | 0.0377 | 3.48 | 2.64 |
| 9 | 32.0 | 0.596 | 0.228 | 0.176 | 0.0391 | 3.29 | 2.68 |
| 10 | 32.0 | 0.537 | 0.214 | 0.249 | 0.0389 | 3.21 | 2.79 |
| 11 | 32.0 | 0.579 | 0.235 | 0.186 | 0.0358 | 3.27 | 2.85 |
| 12 | 32.0 | 0.578 | 0.232 | 0.190 | 0.0306 | 3.27 | 2.89 |
| 13 | 32.0 | 0.584 | 0.232 | 0.183 | 0.0270 | 3.34 | 3.00 |
| 14 | 32.0 | 0.591 | 0.226 | 0.183 | 0.0287 | 3.38 | 3.08 |
| 15 | 32.0 | 0.558 | 0.206 | 0.236 | 0.0351 | 3.43 | 3.26 |
| 16 | 32.0 | 0.623 | 0.168 | 0.209 | 0.0551 | 3.50 | 3.46 |
| 17 | 32.0 | 0.660 | 0.125 | 0.215 | 0.0363 | 3.90 | 3.56 |
| 18 | 32.0 | 0.645 | 0.125 | 0.231 | 0.0401 | 3.94 | 3.86 |
| 19 | 32.0 | 0.630 | 0.103 | 0.267 | 0.0573 | 3.81 | 4.15 |
| 20 | 32.0 | 0.596 | 0.0900 | 0.314 | 0.0481 | 4.17 | 4.41 |
| 21 | 32.0 | 0.586 | 0.0688 | 0.345 | 0.0452 | 4.32 | 4.67 |
| 22 | 32.0 | 0.547 | 0.0612 | 0.391 | 0.0383 | 4.52 | 4.79 |
| 23 | 32.0 | 0.571 | 0.0598 | 0.369 | 0.0397 | 4.73 | 4.90 |
| 24 | 32.0 | 0.513 | 0.0472 | 0.439 | 0.0362 | 4.66 | 5.07 |
| 25 | 32.0 | 0.518 | 0.0496 | 0.432 | 0.0459 | 4.75 | 5.32 |
| 26 | 32.0 | 0.511 | 0.0446 | 0.444 | 0.0692 | 4.53 | 5.57 |
| 27 | 32.0 | 0.391 | 0.0173 | 0.592 | 0.0882 | 3.16 | 5.41 |

## h. Anomalies

- none flagged
