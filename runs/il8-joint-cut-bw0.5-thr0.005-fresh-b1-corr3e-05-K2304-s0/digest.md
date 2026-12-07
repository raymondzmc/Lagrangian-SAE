# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s0

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s0
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 1022 against K 2304, -55.7%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.68% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.08 against train_kl_window_mean 1.14 over the last 10% of steps (-5.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.13 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.05 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 1.06 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1022 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 70: best validation_kl on the probe batch: 0.689 nats
- step 400: spike: one training batch at 3.08 nats against a mean of 1.05 before it
- step 410: spike: one training batch at 10.7 nats against a mean of 1.50 before it
- step 1750: selection numbers at 90% of their final movement
- step 2150: output_share_from_bypass at 90% of its final value
- step 2750: bypass matrix at 90% of its final norm
- step 2800: re-mixing matrix at 90% of its final change
- step 2950: spike: one training batch at 3.99 nats against a mean of 1.66 before it
- step 4200: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (114) from here on
- step 5000: kept set never stops changing (final rate 0.574 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.02 | - | 2110 | - | 0 | 0.509 | 0 | 0 |
| 10 | 5.31 | 5.57 | 3980 | 1.13 | 0.000603 | 0.509 | 0.171 | 0.00371 |
| 20 | 1.86 | 3.52 | 6250 | 3.60 | 0.00248 | 0.347 | 0.498 | 0.00760 |
| 40 | 0.801 | 0.965 | 7750 | 8.85 | 0.0217 | 0.287 | 1.15 | 0.0114 |
| 60 | 0.705 | 0.781 | 7010 | 13.4 | 0.0669 | 0.313 | 1.71 | 0.0141 |
| 120 | 0.747 | 0.855 | 4600 | 21.6 | 0.290 | 0.415 | 3.85 | 0.0224 |
| 220 | 0.881 | 0.974 | 3640 | 28.9 | 0.611 | 0.445 | 6.69 | 0.0290 |
| 420 | 5.77 | 5.94 | 15500 | 52.6 | 1.08 | 0.112 | 11.8 | 0.0112 |
| 800 | 4.75 | 4.77 | 7550 | 157 | 1.39 | 0.108 | 12.8 | 0.0256 |
| 1450 | 4.14 | 3.85 | 3710 | 233 | 2.06 | 0.148 | 14.6 | 0.0451 |
| 2700 | 1.87 | 1.88 | 1350 | 224 | 2.65 | 0.292 | 20.4 | 0.0801 |
| 5000 | 1.06 | 1.15 | 1020 | 114 | 2.64 | 0.341 | 23.1 | 0.0779 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.33 | 0.221 | 0.533 | 0.246 | 3.38 | 2.57 | 3.56 | 3.31 |
| 1 | 14.7 | 0.170 | 0.732 | 0.0978 | 4.48 | 2.27 | 3.68 | 2.93 |
| 2 | 63.4 | 0.276 | 0.662 | 0.0621 | 0.0955 | 6.40 | 4.03 | 2.70 |
| 3 | 7.81 | 0.378 | 0.462 | 0.160 | 0.114 | 5.32 | 3.79 | 2.85 |
| 4 | 10.4 | 0.394 | 0.300 | 0.306 | 0.0664 | 4.52 | 3.62 | 2.86 |
| 5 | 39.5 | 0.485 | 0.246 | 0.269 | 0.0389 | 2.89 | 3.39 | 2.96 |
| 6 | 35.3 | 0.545 | 0.229 | 0.226 | 0.0644 | 4.84 | 3.79 | 2.98 |
| 7 | 33.0 | 0.623 | 0.237 | 0.140 | 0.0367 | 4.56 | 3.82 | 3.02 |
| 8 | 36.8 | 0.661 | 0.214 | 0.125 | 0.0431 | 2.41 | 3.11 | 3.03 |
| 9 | 27.5 | 0.628 | 0.223 | 0.148 | 0.0426 | 2.17 | 2.93 | 3.02 |
| 10 | 22.3 | 0.605 | 0.219 | 0.176 | 0.0440 | 1.85 | 3.04 | 3.02 |
| 11 | 22.6 | 0.589 | 0.224 | 0.187 | 0.0460 | 1.95 | 2.91 | 3.04 |
| 12 | 21.8 | 0.578 | 0.213 | 0.209 | 0.0467 | 1.95 | 2.93 | 3.07 |
| 13 | 21.2 | 0.603 | 0.228 | 0.169 | 0.0383 | 1.91 | 3.02 | 3.08 |
| 14 | 17.8 | 0.589 | 0.238 | 0.173 | 0.0408 | 1.90 | 3.03 | 3.10 |
| 15 | 16.2 | 0.596 | 0.255 | 0.149 | 0.0382 | 1.89 | 2.99 | 3.13 |
| 16 | 11.0 | 0.495 | 0.243 | 0.262 | 0.0312 | 1.78 | 3.09 | 3.18 |
| 17 | 10.3 | 0.527 | 0.273 | 0.200 | 0.0346 | 1.61 | 2.87 | 3.26 |
| 18 | 12.4 | 0.597 | 0.256 | 0.147 | 0.0329 | 1.63 | 3.29 | 3.33 |
| 19 | 16.6 | 0.573 | 0.207 | 0.220 | 0.0309 | 1.60 | 3.60 | 3.43 |
| 20 | 19.8 | 0.645 | 0.207 | 0.147 | 0.0293 | 1.78 | 3.86 | 3.49 |
| 21 | 21.5 | 0.708 | 0.193 | 0.0988 | 0.0347 | 1.81 | 4.09 | 3.57 |
| 22 | 23.1 | 0.702 | 0.147 | 0.151 | 0.0455 | 1.67 | 4.20 | 3.76 |
| 23 | 24.2 | 0.677 | 0.118 | 0.204 | 0.0448 | 1.78 | 4.24 | 3.90 |
| 24 | 28.9 | 0.642 | 0.0973 | 0.261 | 0.0360 | 2.02 | 4.34 | 4.03 |
| 25 | 38.4 | 0.702 | 0.0958 | 0.202 | 0.0296 | 2.50 | 4.51 | 4.14 |
| 26 | 48.7 | 0.687 | 0.0860 | 0.227 | 0.0277 | 2.81 | 4.69 | 4.24 |
| 27 | 45.6 | 0.688 | 0.0828 | 0.229 | 0.0299 | 2.81 | 4.69 | 4.33 |
| 28 | 38.3 | 0.658 | 0.0733 | 0.268 | 0.0336 | 2.67 | 4.75 | 4.43 |
| 29 | 64.3 | 0.637 | 0.0594 | 0.303 | 0.0225 | 2.96 | 4.71 | 4.52 |
| 30 | 71.4 | 0.596 | 0.0503 | 0.353 | 0.0218 | 3.11 | 4.76 | 4.57 |
| 31 | 60.8 | 0.577 | 0.0463 | 0.376 | 0.0266 | 3.22 | 4.75 | 4.64 |
| 32 | 37.9 | 0.596 | 0.0506 | 0.353 | 0.0375 | 3.06 | 4.98 | 4.78 |
| 33 | 22.9 | 0.485 | 0.0442 | 0.471 | 0.0399 | 3.06 | 4.83 | 4.88 |
| 34 | 12.3 | 0.210 | 0.0282 | 0.762 | 0.0768 | 2.61 | 3.70 | 4.96 |
| 35 | 20.0 | 0.540 | 0.0110 | 0.449 | 0.199 | 1.10 | 3.05 | 4.73 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (64.0): [0]
- layer 1 alone costs 4.48 nats, 115 times the median layer
- the mask needs a scale of 0.701 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.500
- validation_kl ends +54.4% above its best (step 70)
- the probe took 1410 of 10900 seconds, over the 10% allowed
- layers whose output is more than half bypass: [0, 1, 2]
