# Digest: il17-fixedkl-pilot-a1-t0.4049-K3584-s1

## a. Header

- run: il17-fixedkl-pilot-a1-t0.4049-K3584-s1
- parent: il17-fixedkl-pilot-a1-t0.4049-K3584-s42
- git commit: f81c4cacd1
- model: Qwen/Qwen3-1.7B; K = nan neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 (data order 1) in place of 42; attempt 1's controller at the 128-a-layer target (0.4049) on Qwen3-1.7B, unchanged
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seed 42 passed at this target. On Qwen3-0.6B the 64 target passed on all three seeds and the 128 target missed narrowly
on seeds 0 and 1; Qwen3-1.7B landed nearer step 2's count than Qwen3-0.6B did.

**Predictions**

- pass: validation KL within 2% of 0.4049 (0.3968 to 0.4130) and the count within 10% of step 2's 94.5 a layer
  (85.0 to 104.0)
- the count rises above its start early and comes down, as on seed 42

## c. Health flags

- reached the count: no (active_count 2552 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.381 against train_kl_window_mean 0.401 over the last 10% of steps (-5.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.399 | 0.405 [-1.5%] | - | 0.409 [-2.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.01 | 0.380 [+1744.9%] | - | 6.71 [+4.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.387 | 0.380 [+1.8%] | - | 0.372 [+3.9%] |
| active_count, final step (neurons per token; nearer K is better) | 2552 | 3584 | - | 2477 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2450: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 2700: best validation_kl on the probe batch: 0.350 nats
- step 2850: output_share_from_bypass at 90% of its final value
- step 3300: spike: one training batch at 1.35 nats against a mean of 0.397 before it
- step 3550: spike: one training batch at 1.10 nats against a mean of 0.401 before it
- step 3650: selection numbers at 90% of their final movement
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 3900: spike: one training batch at 1.69 nats against a mean of 0.386 before it
- step 5000: multiplier within 1% of its final value (0.000159) from here on
- step 5000: kept set never stops changing (final rate 0.269 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.76 | - | 3350 | - | 0 | 0.00835 | 0 | 0 |
| 10 | 1.78 | 2.54 | 3960 | 0 | 0.000862 | 0.00707 | 0.0884 | 0.000560 |
| 20 | 1.29 | 1.49 | 4920 | 0 | 0.00240 | 0.00569 | 0.247 | 0.00134 |
| 40 | 0.735 | 0.866 | 5090 | 0 | 0.00595 | 0.00550 | 0.527 | 0.00243 |
| 60 | 0.584 | 0.652 | 5480 | 0 | 0.00918 | 0.00511 | 0.756 | 0.00321 |
| 120 | 0.450 | 0.500 | 5770 | 0 | 0.0204 | 0.00485 | 1.42 | 0.00441 |
| 220 | 0.416 | 0.436 | 5910 | 0 | 0.0350 | 0.00473 | 2.24 | 0.00542 |
| 420 | 0.361 | 0.370 | 6270 | 1.30e-05 | 0.0579 | 0.00447 | 3.47 | 0.00638 |
| 800 | 0.366 | 0.376 | 5270 | 0.000122 | 0.0907 | 0.00532 | 5.31 | 0.00809 |
| 1450 | 0.389 | 0.422 | 3550 | 8.85e-05 | 0.271 | 0.00788 | 7.51 | 0.0106 |
| 2700 | 0.350 | 0.383 | 3530 | 0.000119 | 0.303 | 0.00794 | 9.65 | 0.0122 |
| 5000 | 0.387 | 0.404 | 2550 | 0.000159 | 0.467 | 0.0110 | 10.4 | 0.0138 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 62.4 | 0.590 | 0.162 | 0.247 | 0.0728 | 0.300 | 1.15 | 1.12 |
| 1 | 61.6 | 0.466 | 0.142 | 0.392 | 0.0421 | 0.369 | 1.60 | 1.38 |
| 2 | 60.6 | 0.598 | 0.157 | 0.246 | 0.0512 | 0.440 | 1.81 | 1.53 |
| 3 | 57.9 | 0.525 | 0.119 | 0.356 | 0.0553 | 0.467 | 1.77 | 1.57 |
| 4 | 57.9 | 0.646 | 0.134 | 0.220 | 0.0551 | 0.520 | 1.86 | 1.57 |
| 5 | 72.1 | 0.704 | 0.128 | 0.168 | 0.0566 | 0.487 | 1.79 | 1.58 |
| 6 | 76.4 | 0.736 | 0.122 | 0.141 | 0.0527 | 0.528 | 1.90 | 1.62 |
| 7 | 59.2 | 0.717 | 0.124 | 0.159 | 0.0454 | 0.539 | 1.84 | 1.66 |
| 8 | 68.6 | 0.737 | 0.116 | 0.148 | 0.0407 | 0.537 | 1.93 | 1.68 |
| 9 | 66.7 | 0.696 | 0.0983 | 0.206 | 0.0383 | 0.443 | 1.87 | 1.72 |
| 10 | 72.2 | 0.602 | 0.0774 | 0.320 | 0.0371 | 0.379 | 1.87 | 1.76 |
| 11 | 62.6 | 0.711 | 0.0904 | 0.198 | 0.0350 | 0.377 | 1.85 | 1.77 |
| 12 | 58.4 | 0.730 | 0.0962 | 0.174 | 0.0320 | 0.387 | 1.88 | 1.80 |
| 13 | 60.7 | 0.735 | 0.0924 | 0.173 | 0.0272 | 0.430 | 1.91 | 1.83 |
| 14 | 69.8 | 0.763 | 0.0826 | 0.154 | 0.0236 | 0.417 | 1.96 | 1.87 |
| 15 | 72.2 | 0.722 | 0.0767 | 0.201 | 0.0245 | 0.386 | 1.99 | 1.96 |
| 16 | 114 | 0.809 | 0.0427 | 0.148 | 0.0427 | 0.234 | 2.13 | 2.01 |
| 17 | 93.7 | 0.747 | 0.0316 | 0.221 | 0.0200 | 0.364 | 2.20 | 2.00 |
| 18 | 99.0 | 0.754 | 0.0279 | 0.218 | 0.0187 | 0.354 | 2.18 | 2.06 |
| 19 | 108 | 0.765 | 0.0185 | 0.216 | 0.0204 | 0.264 | 2.15 | 2.06 |
| 20 | 109 | 0.708 | 0.0135 | 0.279 | 0.0152 | 0.369 | 2.20 | 2.11 |
| 21 | 117 | 0.708 | 0.0102 | 0.281 | 0.0106 | 0.452 | 2.23 | 2.11 |
| 22 | 128 | 0.667 | 0.00823 | 0.325 | 0.00712 | 0.663 | 2.23 | 2.13 |
| 23 | 140 | 0.680 | 0.00747 | 0.313 | 0.00453 | 0.835 | 2.27 | 2.11 |
| 24 | 147 | 0.596 | 0.00539 | 0.398 | 0.00628 | 0.830 | 2.19 | 2.11 |
| 25 | 160 | 0.606 | 0.00446 | 0.389 | 0.00733 | 0.780 | 2.19 | 2.12 |
| 26 | 164 | 0.487 | 0.00324 | 0.510 | 0.0114 | 0.597 | 2.04 | 2.13 |
| 27 | 136 | 0.393 | 0.00111 | 0.606 | 0.0151 | 0.326 | 1.44 | 2.06 |

## h. Anomalies

- the mask needs a scale of 59.1 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.500
- validation_kl ends +10.5% above its best (step 2700)
