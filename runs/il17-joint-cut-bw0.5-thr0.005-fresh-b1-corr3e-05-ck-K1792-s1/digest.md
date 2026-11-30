# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K1792-s1

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K1792-s1
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: no (active_count 1738 against K 1792, -3.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.455 against train_kl_window_mean 0.467 over the last 10% of steps (-2.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.462 | 0.462 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.449 | 0.449 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.456 | 0.456 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1738 | 1738 | - | - |
| trained numbers (count) | 235110400 | 235110400 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 340: selection numbers at 90% of their final movement
- step 1800: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4500: best validation_kl on the probe batch: 0.447 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0161) from here on
- step 5000: kept set never stops changing (final rate 0.278 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1550 | - | 0 | 0.706 | 0 | 0 |
| 10 | 3.69 | 4.30 | 1850 | 0.235 | 0.000777 | 0.709 | 0.0876 | 0.000650 |
| 20 | 2.62 | 2.95 | 2540 | 0.980 | 0.00235 | 0.617 | 0.255 | 0.00164 |
| 40 | 1.12 | 1.44 | 2900 | 2.46 | 0.00689 | 0.566 | 0.590 | 0.00323 |
| 60 | 0.868 | 1.05 | 3100 | 4.18 | 0.0178 | 0.535 | 0.842 | 0.00432 |
| 120 | 0.746 | 0.758 | 2390 | 7.48 | 0.143 | 0.608 | 1.50 | 0.00593 |
| 220 | 0.744 | 0.811 | 1700 | 8.23 | 0.342 | 0.608 | 2.44 | 0.00858 |
| 420 | 0.692 | 0.686 | 1610 | 6.71 | 0.380 | 0.587 | 3.70 | 0.0105 |
| 800 | 0.624 | 0.643 | 1600 | 3.63 | 0.415 | 0.588 | 5.46 | 0.0121 |
| 1450 | 0.543 | 0.571 | 1710 | 0.102 | 0.410 | 0.591 | 7.55 | 0.0134 |
| 2700 | 0.496 | 0.512 | 1750 | 0.0631 | 0.422 | 0.572 | 9.70 | 0.0147 |
| 5000 | 0.456 | 0.471 | 1740 | 0.0161 | 0.414 | 0.548 | 10.4 | 0.0153 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 39.3 | 0.594 | 0.147 | 0.259 | 0.0746 | 0.223 | 0.691 | 0.655 |
| 1 | 38.3 | 0.441 | 0.158 | 0.401 | 0.0481 | 0.290 | 1.33 | 1.28 |
| 2 | 36.2 | 0.583 | 0.166 | 0.251 | 0.0589 | 0.434 | 1.73 | 1.48 |
| 3 | 33.6 | 0.512 | 0.128 | 0.360 | 0.0597 | 0.462 | 1.72 | 1.54 |
| 4 | 38.4 | 0.644 | 0.139 | 0.217 | 0.0604 | 0.508 | 1.89 | 1.52 |
| 5 | 47.7 | 0.700 | 0.134 | 0.166 | 0.0603 | 0.463 | 1.80 | 1.53 |
| 6 | 53.2 | 0.731 | 0.128 | 0.141 | 0.0588 | 0.488 | 1.90 | 1.57 |
| 7 | 42.7 | 0.716 | 0.126 | 0.158 | 0.0468 | 0.484 | 1.85 | 1.61 |
| 8 | 45.7 | 0.732 | 0.119 | 0.149 | 0.0455 | 0.466 | 1.90 | 1.64 |
| 9 | 39.2 | 0.684 | 0.101 | 0.214 | 0.0444 | 0.374 | 1.86 | 1.69 |
| 10 | 41.9 | 0.577 | 0.0838 | 0.339 | 0.0451 | 0.315 | 1.83 | 1.75 |
| 11 | 35.2 | 0.683 | 0.0997 | 0.218 | 0.0418 | 0.326 | 1.78 | 1.77 |
| 12 | 32.3 | 0.696 | 0.110 | 0.194 | 0.0345 | 0.329 | 1.77 | 1.80 |
| 13 | 33.5 | 0.701 | 0.105 | 0.194 | 0.0313 | 0.353 | 1.81 | 1.85 |
| 14 | 39.5 | 0.730 | 0.0949 | 0.175 | 0.0271 | 0.342 | 1.88 | 1.89 |
| 15 | 41.1 | 0.685 | 0.0876 | 0.227 | 0.0274 | 0.316 | 1.90 | 2.02 |
| 16 | 88.9 | 0.793 | 0.0469 | 0.160 | 0.0437 | 0.203 | 2.18 | 2.11 |
| 17 | 59.3 | 0.726 | 0.0355 | 0.239 | 0.0241 | 0.284 | 2.28 | 2.11 |
| 18 | 66.4 | 0.732 | 0.0312 | 0.236 | 0.0221 | 0.280 | 2.25 | 2.21 |
| 19 | 78.6 | 0.745 | 0.0210 | 0.234 | 0.0226 | 0.234 | 2.24 | 2.23 |
| 20 | 77.6 | 0.685 | 0.0157 | 0.299 | 0.0177 | 0.295 | 2.31 | 2.35 |
| 21 | 81.6 | 0.689 | 0.0121 | 0.298 | 0.0135 | 0.365 | 2.36 | 2.38 |
| 22 | 88.2 | 0.648 | 0.00983 | 0.342 | 0.00897 | 0.590 | 2.35 | 2.39 |
| 23 | 102 | 0.661 | 0.00883 | 0.330 | 0.00636 | 0.778 | 2.40 | 2.36 |
| 24 | 111 | 0.577 | 0.00635 | 0.416 | 0.00798 | 0.799 | 2.31 | 2.35 |
| 25 | 125 | 0.587 | 0.00518 | 0.408 | 0.00868 | 0.758 | 2.30 | 2.38 |
| 26 | 125 | 0.459 | 0.00368 | 0.537 | 0.0139 | 0.581 | 2.11 | 2.39 |
| 27 | 95.6 | 0.360 | 0.00129 | 0.638 | 0.0196 | 0.257 | 1.47 | 2.32 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
