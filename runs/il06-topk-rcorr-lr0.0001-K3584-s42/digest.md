# Digest: il06-topk-rcorr-lr0.0001-K3584-s42

## a. Header

- run: il06-topk-rcorr-lr0.0001-K3584-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 128 neurons a layer (K = 3584) in place of 64
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1...

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B6: the baseline at each new count, to set beside the correction with no neuron kept (1.56 nats). The bypass lead stays closed only where the gap is large.

**Predictions**

- validation KL far below 1.56 at every count; the smallest gap at 32 a layer, where it is expected near the 1% baseline's 0.557
- the rate 1e-4 is not tuned at this count: the number is a reference for the gap, not a tuned baseline

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.69% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.329 against train_kl_window_mean 0.340 over the last 10% of steps (-3.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.336 | 0.435 [-22.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.326 | 0.429 [-23.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.326 | 0.429 [-23.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2000: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 2900: spike: one training batch at 1.05 nats against a mean of 0.399 before it
- step 2950: spike: one training batch at 1.26 nats against a mean of 0.416 before it
- step 3700: spike: one training batch at 1.16 nats against a mean of 0.360 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.324 nats
- step 5000: kept set never stops changing (final rate 0.199 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.63 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.17 | 1.33 | 3580 | 1.00 | 0.155 | 0.00318 |
| 20 | 0.854 | 0.977 | 3580 | 1.00 | 0.382 | 0.00726 |
| 40 | 0.656 | 0.721 | 3580 | 1.00 | 0.805 | 0.0128 |
| 60 | 0.594 | 0.654 | 3580 | 1.00 | 1.21 | 0.0156 |
| 120 | 0.546 | 0.560 | 3580 | 1.00 | 2.79 | 0.0224 |
| 220 | 0.514 | 0.528 | 3580 | 1.00 | 4.78 | 0.0286 |
| 420 | 0.498 | 0.494 | 3580 | 1.00 | 7.40 | 0.0364 |
| 800 | 0.470 | 0.498 | 3580 | 1.00 | 10.7 | 0.0455 |
| 1450 | 0.451 | 0.444 | 3580 | 1.00 | 14.0 | 0.0530 |
| 2700 | 0.399 | 0.419 | 3580 | 1.00 | 17.0 | 0.0609 |
| 5000 | 0.326 | 0.345 | 3580 | 1.00 | 17.9 | 0.0634 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.469 | 0.340 | 0.190 | 0.0924 | 2.91 | 2.34 |
| 1 | 128 | 0.450 | 0.301 | 0.248 | 0.121 | 3.17 | 2.56 |
| 2 | 128 | 0.495 | 0.302 | 0.203 | 0.0803 | 3.29 | 2.67 |
| 3 | 128 | 0.553 | 0.256 | 0.191 | 0.0643 | 3.34 | 2.77 |
| 4 | 128 | 0.608 | 0.254 | 0.138 | 0.0610 | 3.30 | 2.83 |
| 5 | 128 | 0.613 | 0.253 | 0.134 | 0.0539 | 3.31 | 2.79 |
| 6 | 128 | 0.663 | 0.241 | 0.0954 | 0.0460 | 3.46 | 2.87 |
| 7 | 128 | 0.653 | 0.229 | 0.118 | 0.0344 | 3.44 | 2.89 |
| 8 | 128 | 0.654 | 0.227 | 0.119 | 0.0294 | 3.48 | 2.88 |
| 9 | 128 | 0.643 | 0.208 | 0.150 | 0.0276 | 3.35 | 2.90 |
| 10 | 128 | 0.599 | 0.192 | 0.209 | 0.0299 | 3.25 | 2.94 |
| 11 | 128 | 0.662 | 0.192 | 0.146 | 0.0234 | 3.30 | 2.95 |
| 12 | 128 | 0.657 | 0.186 | 0.157 | 0.0215 | 3.32 | 2.97 |
| 13 | 128 | 0.665 | 0.187 | 0.148 | 0.0185 | 3.35 | 3.02 |
| 14 | 128 | 0.675 | 0.177 | 0.148 | 0.0197 | 3.32 | 3.07 |
| 15 | 128 | 0.643 | 0.162 | 0.195 | 0.0252 | 3.32 | 3.17 |
| 16 | 128 | 0.719 | 0.124 | 0.157 | 0.0307 | 3.22 | 3.31 |
| 17 | 128 | 0.714 | 0.106 | 0.180 | 0.0214 | 3.44 | 3.36 |
| 18 | 128 | 0.719 | 0.0989 | 0.182 | 0.0216 | 3.48 | 3.49 |
| 19 | 128 | 0.718 | 0.0763 | 0.206 | 0.0276 | 3.44 | 3.61 |
| 20 | 128 | 0.688 | 0.0637 | 0.249 | 0.0214 | 3.43 | 3.69 |
| 21 | 128 | 0.670 | 0.0462 | 0.284 | 0.0184 | 3.41 | 3.73 |
| 22 | 128 | 0.632 | 0.0408 | 0.327 | 0.0136 | 3.56 | 3.69 |
| 23 | 128 | 0.652 | 0.0384 | 0.309 | 0.0134 | 3.69 | 3.70 |
| 24 | 128 | 0.595 | 0.0306 | 0.374 | 0.0145 | 3.73 | 3.77 |
| 25 | 128 | 0.618 | 0.0328 | 0.349 | 0.0197 | 3.82 | 3.90 |
| 26 | 128 | 0.622 | 0.0295 | 0.348 | 0.0289 | 3.60 | 4.02 |
| 27 | 128 | 0.436 | 0.0125 | 0.551 | 0.0372 | 2.79 | 3.82 |

## h. Anomalies

- none flagged
