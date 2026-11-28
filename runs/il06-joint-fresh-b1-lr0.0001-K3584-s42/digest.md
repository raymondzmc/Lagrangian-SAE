# Digest: il06-joint-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il06-joint-fresh-b1-lr0.0001-K3584-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64; thresholds at 0.1, the correction at 0.0001
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Reference: the joint arm's grid at 128 a layer. At 64 it leads the baseline by 11% to 15%; at 154 a layer on the old text (5%) the lead was 4%, inside the noise.

**Predictions**

- compare with il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- the lead at 128 lies between the 64-a-layer one (11.5% at this budget) and the 154-a-layer one (4%)

## c. Health flags

- reached the count: yes (active_count 3579 against K 3584, -0.1%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.50% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.288 against train_kl_window_mean 0.301 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.300 | 0.334 [-10.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.286 | 0.318 [-10.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.286 | 0.318 [-10.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3579 | 3584 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 2.14 nats against a mean of 0.491 before it
- step 430: spike: one training batch at 1.29 nats against a mean of 0.588 before it
- step 750: spike: one training batch at 1.60 nats against a mean of 0.498 before it
- step 1750: selection numbers at 90% of their final movement
- step 1950: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 4500: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.286 nats
- step 5000: multiplier within 1% of its final value (0.0614) from here on
- step 5000: kept set never stops changing (final rate 0.214 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.96 | - | 4100 | - | 0 | 0.269 | 0 | 0 |
| 10 | 2.66 | 2.61 | 6760 | 1.03 | 0.00684 | 0.256 | 0.166 | 0.00389 |
| 20 | 1.29 | 1.60 | 6170 | 1.94 | 0.0226 | 0.275 | 0.396 | 0.00832 |
| 40 | 0.810 | 0.878 | 5070 | 2.79 | 0.0976 | 0.326 | 0.824 | 0.0144 |
| 60 | 0.711 | 0.736 | 3820 | 2.87 | 0.222 | 0.373 | 1.15 | 0.0169 |
| 120 | 0.695 | 0.654 | 3550 | 2.53 | 0.358 | 0.410 | 2.64 | 0.0238 |
| 220 | 0.514 | 0.525 | 3510 | 2.02 | 0.437 | 0.433 | 3.96 | 0.0268 |
| 420 | 0.581 | 0.588 | 3620 | 1.59 | 0.598 | 0.460 | 7.03 | 0.0360 |
| 800 | 0.437 | 0.495 | 3460 | 0.602 | 0.745 | 0.472 | 9.51 | 0.0405 |
| 1450 | 0.413 | 0.426 | 3570 | 0.196 | 0.890 | 0.472 | 12.2 | 0.0467 |
| 2700 | 0.364 | 0.375 | 3610 | 0.152 | 1.02 | 0.479 | 14.8 | 0.0532 |
| 5000 | 0.286 | 0.300 | 3580 | 0.0614 | 1.03 | 0.492 | 15.5 | 0.0553 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 119 | 0.490 | 0.305 | 0.205 | 0.0828 | 0.469 | 2.24 | 1.84 |
| 1 | 76.1 | 0.438 | 0.276 | 0.286 | 0.0703 | 0.787 | 2.61 | 2.08 |
| 2 | 69.1 | 0.463 | 0.277 | 0.260 | 0.0700 | 0.695 | 2.77 | 2.20 |
| 3 | 64.4 | 0.540 | 0.234 | 0.226 | 0.0615 | 0.778 | 2.85 | 2.28 |
| 4 | 67.4 | 0.608 | 0.231 | 0.161 | 0.0614 | 0.782 | 2.88 | 2.33 |
| 5 | 74.2 | 0.608 | 0.234 | 0.158 | 0.0559 | 0.714 | 2.82 | 2.30 |
| 6 | 81.0 | 0.667 | 0.223 | 0.110 | 0.0514 | 0.734 | 2.98 | 2.36 |
| 7 | 68.3 | 0.644 | 0.220 | 0.136 | 0.0389 | 0.729 | 2.90 | 2.40 |
| 8 | 70.6 | 0.646 | 0.215 | 0.139 | 0.0346 | 0.714 | 2.94 | 2.38 |
| 9 | 75.1 | 0.627 | 0.198 | 0.175 | 0.0316 | 0.727 | 2.87 | 2.45 |
| 10 | 94.8 | 0.580 | 0.179 | 0.241 | 0.0306 | 0.758 | 2.83 | 2.56 |
| 11 | 96.7 | 0.637 | 0.190 | 0.173 | 0.0271 | 0.756 | 2.94 | 2.58 |
| 12 | 95.4 | 0.631 | 0.188 | 0.181 | 0.0254 | 0.738 | 2.93 | 2.59 |
| 13 | 87.8 | 0.640 | 0.187 | 0.173 | 0.0218 | 0.800 | 2.95 | 2.64 |
| 14 | 108 | 0.660 | 0.172 | 0.167 | 0.0234 | 0.835 | 2.96 | 2.68 |
| 15 | 119 | 0.628 | 0.160 | 0.212 | 0.0271 | 0.829 | 2.94 | 2.80 |
| 16 | 222 | 0.740 | 0.105 | 0.155 | 0.0264 | 0.847 | 2.85 | 2.85 |
| 17 | 145 | 0.718 | 0.0965 | 0.185 | 0.0221 | 0.953 | 3.06 | 2.90 |
| 18 | 178 | 0.728 | 0.0911 | 0.181 | 0.0216 | 1.07 | 3.21 | 3.13 |
| 19 | 235 | 0.737 | 0.0676 | 0.196 | 0.0208 | 1.10 | 3.04 | 3.27 |
| 20 | 207 | 0.703 | 0.0569 | 0.240 | 0.0170 | 1.26 | 3.13 | 3.32 |
| 21 | 198 | 0.684 | 0.0407 | 0.275 | 0.0147 | 1.60 | 3.06 | 3.33 |
| 22 | 156 | 0.643 | 0.0365 | 0.321 | 0.0115 | 2.06 | 3.11 | 3.29 |
| 23 | 138 | 0.661 | 0.0337 | 0.306 | 0.0105 | 2.50 | 3.21 | 3.27 |
| 24 | 147 | 0.610 | 0.0265 | 0.364 | 0.00935 | 2.63 | 3.19 | 3.29 |
| 25 | 177 | 0.631 | 0.0268 | 0.342 | 0.00902 | 2.61 | 3.24 | 3.38 |
| 26 | 241 | 0.640 | 0.0232 | 0.337 | 0.0131 | 2.40 | 3.05 | 3.46 |
| 27 | 168 | 0.431 | 0.0102 | 0.559 | 0.0233 | 3.47 | 2.25 | 3.44 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
