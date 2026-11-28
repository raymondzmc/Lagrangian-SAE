# Digest: il06-joint-lr0.0001-K1792-s42

## a. Header

- run: il06-joint-lr0.0001-K1792-s42
- parent: il06-joint-K4312-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 64 neurons a layer on average (K = 1,792) in place of 154; thresholds at 0.1, the correction at 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 4312.0 -> 1792.0
  - objective.terms: [{'count': 'active', 'target': 4312.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 4312.0 -> 1792.0
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B1 for the joint arm, and its reference at the main count. Not a comparison with the baseline yet: that waits for the noise and the learning curves.

**Predictions**

- reaches the count within 2% of K
- validation KL at exactly K between the 1% joint run's 0.473 and the 5% one's 0.297
- still improving at the end: yes

## c. Health flags

- reached the count: yes (active_count 1782 against K 1792, -0.6%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.368 against train_kl_window_mean 0.384 over the last 10% of steps (-4.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.379 | 0.435 [-12.7%] | 0.989 [-61.7%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.363 | 0.429 [-15.3%] | 0.961 [-62.2%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.362 | 0.429 [-15.6%] | 0.957 [-62.2%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1782 | 1792 | 1763 | - |
| trained numbers (count) | 58834944 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1150: spike: one training batch at 1.34 nats against a mean of 0.540 before it
- step 1850: selection numbers at 90% of their final movement
- step 2000: output_share_from_bypass at 90% of its final value
- step 2300: spike: one training batch at 1.28 nats against a mean of 0.479 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2350: spike: one training batch at 1.63 nats against a mean of 0.505 before it
- step 2450: bypass matrix at 90% of its final norm
- step 4450: active_count within 1% of K from here on
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: multiplier within 1% of its final value (0.139) from here on
- step 5000: best validation_kl on the probe batch: 0.362 nats
- step 5000: kept set never stops changing (final rate 0.232 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.52 | - | 2060 | - | 0 | 0.207 | 0 | 0 |
| 10 | 3.84 | 3.94 | 4510 | 1.61 | 0.00516 | 0.184 | 0.164 | 0.00422 |
| 20 | 2.35 | 2.41 | 3810 | 2.72 | 0.0195 | 0.208 | 0.387 | 0.00903 |
| 40 | 1.17 | 1.28 | 3040 | 4.18 | 0.0897 | 0.255 | 0.812 | 0.0161 |
| 60 | 1.00 | 1.06 | 2170 | 4.79 | 0.209 | 0.302 | 1.16 | 0.0202 |
| 120 | 0.860 | 0.847 | 1580 | 4.12 | 0.376 | 0.328 | 2.28 | 0.0268 |
| 220 | 0.722 | 0.713 | 1630 | 3.47 | 0.433 | 0.347 | 3.62 | 0.0307 |
| 420 | 0.628 | 0.603 | 1660 | 2.44 | 0.512 | 0.369 | 5.51 | 0.0360 |
| 800 | 0.555 | 0.574 | 1730 | 0.915 | 0.668 | 0.396 | 8.72 | 0.0439 |
| 1450 | 0.535 | 0.506 | 1800 | 0.315 | 0.816 | 0.409 | 11.9 | 0.0517 |
| 2700 | 0.451 | 0.460 | 1780 | 0.213 | 0.955 | 0.415 | 15.1 | 0.0598 |
| 5000 | 0.362 | 0.388 | 1780 | 0.139 | 0.979 | 0.419 | 16.1 | 0.0626 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 53.1 | 0.475 | 0.311 | 0.215 | 0.0872 | 0.409 | 2.30 | 1.84 |
| 1 | 33.8 | 0.408 | 0.292 | 0.299 | 0.0876 | 0.713 | 2.44 | 2.03 |
| 2 | 28.7 | 0.437 | 0.310 | 0.253 | 0.0811 | 0.688 | 2.69 | 2.24 |
| 3 | 26.2 | 0.512 | 0.248 | 0.240 | 0.0744 | 0.757 | 2.82 | 2.29 |
| 4 | 29.0 | 0.586 | 0.243 | 0.171 | 0.0650 | 0.768 | 2.87 | 2.31 |
| 5 | 34.3 | 0.582 | 0.249 | 0.170 | 0.0612 | 0.710 | 2.83 | 2.25 |
| 6 | 37.1 | 0.637 | 0.243 | 0.120 | 0.0575 | 0.719 | 3.01 | 2.32 |
| 7 | 32.1 | 0.616 | 0.236 | 0.148 | 0.0439 | 0.707 | 2.94 | 2.37 |
| 8 | 32.2 | 0.611 | 0.237 | 0.152 | 0.0386 | 0.665 | 2.95 | 2.36 |
| 9 | 32.5 | 0.585 | 0.219 | 0.195 | 0.0376 | 0.648 | 2.89 | 2.43 |
| 10 | 39.3 | 0.536 | 0.198 | 0.266 | 0.0377 | 0.686 | 2.74 | 2.57 |
| 11 | 36.2 | 0.570 | 0.226 | 0.203 | 0.0339 | 0.677 | 2.81 | 2.61 |
| 12 | 34.5 | 0.570 | 0.226 | 0.204 | 0.0307 | 0.683 | 2.75 | 2.61 |
| 13 | 33.3 | 0.583 | 0.220 | 0.196 | 0.0273 | 0.715 | 2.78 | 2.68 |
| 14 | 41.8 | 0.605 | 0.206 | 0.190 | 0.0282 | 0.750 | 2.85 | 2.73 |
| 15 | 43.6 | 0.570 | 0.190 | 0.240 | 0.0336 | 0.780 | 2.93 | 2.93 |
| 16 | 102 | 0.705 | 0.125 | 0.170 | 0.0378 | 0.810 | 3.10 | 3.01 |
| 17 | 66.3 | 0.695 | 0.108 | 0.197 | 0.0304 | 0.925 | 3.32 | 3.07 |
| 18 | 87.1 | 0.698 | 0.105 | 0.197 | 0.0296 | 1.10 | 3.48 | 3.41 |
| 19 | 112 | 0.707 | 0.0803 | 0.212 | 0.0325 | 1.15 | 3.36 | 3.58 |
| 20 | 108 | 0.680 | 0.0693 | 0.251 | 0.0268 | 1.34 | 3.47 | 3.69 |
| 21 | 113 | 0.669 | 0.0493 | 0.282 | 0.0226 | 1.70 | 3.42 | 3.75 |
| 22 | 89.5 | 0.624 | 0.0439 | 0.333 | 0.0173 | 2.12 | 3.45 | 3.71 |
| 23 | 84.4 | 0.638 | 0.0411 | 0.321 | 0.0155 | 2.58 | 3.51 | 3.68 |
| 24 | 87.3 | 0.579 | 0.0337 | 0.387 | 0.0156 | 2.63 | 3.45 | 3.73 |
| 25 | 108 | 0.607 | 0.0336 | 0.359 | 0.0143 | 2.42 | 3.50 | 3.85 |
| 26 | 147 | 0.620 | 0.0283 | 0.352 | 0.0207 | 2.08 | 3.35 | 3.98 |
| 27 | 110 | 0.429 | 0.0112 | 0.560 | 0.0286 | 2.51 | 2.42 | 4.03 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.497
