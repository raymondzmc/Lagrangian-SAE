# Digest: il06-joint-remix-K4312-s42

## a. Header

- run: il06-joint-remix-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon
- change from the parent: the correction has no bypass from the MLP's input: re-mixing matrix and offset only
- config diff from the parent:
  - trainable.correction: recon_skip -> recon

## b. Hypothesis and predictions

**Hypothesis**

Tests B: without the bypass the thresholds should matter again. Compare with il06-topk-remix-K4312-s42, not with the baseline.

**Predictions**

- B true: at least 15% below il06-topk-remix-K4312-s42 at exactly K, a larger lead than the joint arm has over the baseline with the bypass
- B false: the lead over il06-topk-remix-K4312-s42 is as small as with the bypass (under 10%)
- selection_movement_from_start larger than in il06-joint-K4312-s42, and kept_overlap_with_reference_mask higher

## c. Health flags

- reached the count: no (active_count 4235 against K 4312, -1.8%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.311 against train_kl_window_mean 0.323 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.321 | 0.334 [-3.9%] | 0.611 [-47.5%] | 0.297 [+8.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.307 | 0.321 [-4.3%] | 0.590 [-48.0%] | 0.289 [+6.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.307 | 0.321 [-4.2%] | 0.600 [-48.8%] | 0.289 [+6.3%] |
| active_count, final step (neurons per token; nearer K is better) | 4235 | 4312 | 4232 | 4283 |
| trained numbers (count) | 29474816 | 29388800 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1650: selection numbers at 90% of their final movement
- step 2450: re-mixing matrix at 90% of its final change
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.307 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.140) from here on
- step 5000: kept set never stops changing (final rate 0.238 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.56 | - | 4420 | - | 0 | 0.292 | 0 | 0 |
| 10 | 2.76 | 2.51 | 5500 | 0.252 | 0.00792 | 0.292 | 0.194 | 0 |
| 20 | 1.75 | 1.86 | 6840 | 0.914 | 0.0216 | 0.290 | 0.523 | 0 |
| 40 | 0.909 | 0.980 | 5780 | 1.77 | 0.0813 | 0.334 | 1.12 | 0 |
| 60 | 0.751 | 0.806 | 4580 | 1.96 | 0.180 | 0.383 | 1.58 | 0 |
| 120 | 0.576 | 0.612 | 4180 | 1.67 | 0.309 | 0.419 | 2.90 | 0 |
| 220 | 0.510 | 0.511 | 4150 | 1.37 | 0.422 | 0.448 | 4.58 | 0 |
| 420 | 0.448 | 0.451 | 4090 | 0.997 | 0.548 | 0.467 | 6.79 | 0 |
| 800 | 0.406 | 0.422 | 4260 | 0.421 | 0.695 | 0.473 | 9.88 | 0 |
| 1450 | 0.385 | 0.387 | 4280 | 0.206 | 0.845 | 0.469 | 13.6 | 0 |
| 2700 | 0.353 | 0.368 | 4260 | 0.187 | 0.961 | 0.482 | 17.3 | 0 |
| 5000 | 0.307 | 0.325 | 4240 | 0.140 | 0.964 | 0.519 | 18.7 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start |
|---|---|---|---|---|---|---|---|
| 0 | 172 | 0.710 | 0 | 0.290 | 0.0579 | 0.426 | 2.43 |
| 1 | 140 | 0.577 | 0 | 0.423 | 0.0527 | 0.656 | 3.44 |
| 2 | 125 | 0.640 | 0 | 0.360 | 0.0652 | 0.604 | 3.57 |
| 3 | 111 | 0.660 | 0 | 0.340 | 0.0596 | 0.691 | 3.76 |
| 4 | 100 | 0.739 | 0 | 0.261 | 0.0579 | 0.671 | 3.95 |
| 5 | 117 | 0.747 | 0 | 0.253 | 0.0509 | 0.600 | 3.75 |
| 6 | 110 | 0.816 | 0 | 0.184 | 0.0489 | 0.613 | 3.84 |
| 7 | 88.7 | 0.772 | 0 | 0.228 | 0.0367 | 0.647 | 3.65 |
| 8 | 85.8 | 0.773 | 0 | 0.227 | 0.0307 | 0.651 | 3.73 |
| 9 | 95.8 | 0.734 | 0 | 0.266 | 0.0300 | 0.671 | 3.67 |
| 10 | 127 | 0.672 | 0 | 0.328 | 0.0271 | 0.684 | 3.68 |
| 11 | 128 | 0.752 | 0 | 0.248 | 0.0230 | 0.688 | 3.72 |
| 12 | 132 | 0.740 | 0 | 0.260 | 0.0215 | 0.679 | 3.66 |
| 13 | 116 | 0.750 | 0 | 0.250 | 0.0185 | 0.722 | 3.64 |
| 14 | 135 | 0.764 | 0 | 0.236 | 0.0190 | 0.752 | 3.71 |
| 15 | 143 | 0.700 | 0 | 0.300 | 0.0232 | 0.779 | 3.74 |
| 16 | 272 | 0.812 | 0 | 0.188 | 0.0208 | 0.799 | 3.83 |
| 17 | 168 | 0.765 | 0 | 0.235 | 0.0181 | 0.881 | 3.82 |
| 18 | 192 | 0.774 | 0 | 0.226 | 0.0176 | 1.02 | 3.75 |
| 19 | 251 | 0.767 | 0 | 0.233 | 0.0179 | 1.06 | 3.58 |
| 20 | 216 | 0.725 | 0 | 0.275 | 0.0155 | 1.20 | 3.46 |
| 21 | 201 | 0.695 | 0 | 0.305 | 0.0132 | 1.56 | 3.36 |
| 22 | 155 | 0.644 | 0 | 0.356 | 0.0104 | 1.96 | 3.32 |
| 23 | 136 | 0.663 | 0 | 0.337 | 0.00966 | 2.35 | 3.36 |
| 24 | 140 | 0.598 | 0 | 0.402 | 0.00877 | 2.52 | 3.30 |
| 25 | 177 | 0.627 | 0 | 0.373 | 0.00836 | 2.44 | 3.34 |
| 26 | 239 | 0.633 | 0 | 0.367 | 0.0103 | 2.29 | 3.14 |
| 27 | 164 | 0.387 | 0 | 0.613 | 0.0119 | 3.48 | 2.24 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
