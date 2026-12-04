# Digest: il17-fixedkl-pilot-a1-t0.5480-K1792-s0

## a. Header

- run: il17-fixedkl-pilot-a1-t0.5480-K1792-s0
- parent: il17-fixedkl-pilot-a1-t0.5480-K1792-s42
- git commit: f81c4cacd1
- model: Qwen/Qwen3-1.7B; K = nan neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 (data order 0) in place of 42; attempt 1's controller at the 64-a-layer target (0.548) on Qwen3-1.7B, unchanged
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seed 42 passed at this target. On Qwen3-0.6B the 64 target passed on all three seeds and the 128 target missed narrowly
on seeds 0 and 1; Qwen3-1.7B landed nearer step 2's count than Qwen3-0.6B did.

**Predictions**

- pass: validation KL within 2% of 0.548 (0.5370 to 0.5590) and the count within 10% of step 2's 46.0 a layer
  (41.4 to 50.6)
- the count rises above its start early and comes down, as on seed 42

## c. Health flags

- reached the count: no (active_count 1288 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +3.59% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.527 against train_kl_window_mean 0.536 over the last 10% of steps (-1.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.546 | 0.548 [-0.3%] | - | 0.547 [-0.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.00 | 0.510 [+1272.8%] | - | 7.66 [-8.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.538 | 0.510 [+5.4%] | - | 0.516 [+4.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1288 | 1792 | - | 1245 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: best validation_kl on the probe batch: 0.469 nats
- step 2100: spike: one training batch at 2.67 nats against a mean of 0.566 before it
- step 2550: re-mixing matrix at 90% of its final change
- step 2800: bypass matrix at 90% of its final norm
- step 2900: output_share_from_bypass at 90% of its final value
- step 2950: spike: one training batch at 3.18 nats against a mean of 0.537 before it
- step 3500: correction_update_to_weight_ratio under 1e-4 from here on
- step 3900: spike: one training batch at 1.94 nats against a mean of 0.506 before it
- step 4300: selection numbers at 90% of their final movement
- step 4850: multiplier within 1% of its final value (0.000691) from here on
- step 5000: kept set never stops changing (final rate 0.312 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1530 | - | 0 | 0.0183 | 0 | 0 |
| 10 | 4.22 | 5.03 | 1600 | 0 | 0.000734 | 0.0175 | 0.0860 | 0.000563 |
| 20 | 3.26 | 3.51 | 1920 | 0 | 0.00216 | 0.0146 | 0.241 | 0.00150 |
| 40 | 1.76 | 1.96 | 2780 | 0 | 0.00580 | 0.0101 | 0.521 | 0.00281 |
| 60 | 1.03 | 1.28 | 2930 | 0 | 0.0102 | 0.00956 | 0.736 | 0.00369 |
| 120 | 0.695 | 0.805 | 3310 | 0 | 0.0228 | 0.00845 | 1.30 | 0.00498 |
| 220 | 0.615 | 0.673 | 3470 | 0 | 0.0378 | 0.00806 | 2.00 | 0.00583 |
| 420 | 0.513 | 0.535 | 3690 | 7.26e-06 | 0.0599 | 0.00758 | 2.99 | 0.00661 |
| 800 | 0.469 | 0.496 | 3290 | 0.000193 | 0.0784 | 0.00850 | 4.43 | 0.00797 |
| 1450 | 0.541 | 0.573 | 1860 | 0.000345 | 0.249 | 0.0151 | 6.37 | 0.0111 |
| 2700 | 0.515 | 0.520 | 1680 | 3.00e-05 | 0.346 | 0.0166 | 8.63 | 0.0135 |
| 5000 | 0.538 | 0.551 | 1290 | 0.000691 | 0.459 | 0.0217 | 9.40 | 0.0152 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 34.8 | 0.605 | 0.129 | 0.266 | 0.0870 | 0.263 | 0.507 | 0.491 |
| 1 | 29.1 | 0.429 | 0.155 | 0.417 | 0.0521 | 0.335 | 1.09 | 1.06 |
| 2 | 30.1 | 0.574 | 0.158 | 0.268 | 0.0612 | 0.465 | 1.48 | 1.25 |
| 3 | 29.4 | 0.512 | 0.121 | 0.368 | 0.0627 | 0.484 | 1.49 | 1.28 |
| 4 | 34.6 | 0.651 | 0.130 | 0.219 | 0.0636 | 0.544 | 1.61 | 1.27 |
| 5 | 43.9 | 0.709 | 0.122 | 0.170 | 0.0648 | 0.500 | 1.44 | 1.25 |
| 6 | 47.2 | 0.744 | 0.114 | 0.142 | 0.0609 | 0.546 | 1.62 | 1.30 |
| 7 | 37.1 | 0.721 | 0.117 | 0.162 | 0.0493 | 0.546 | 1.55 | 1.32 |
| 8 | 39.3 | 0.741 | 0.106 | 0.153 | 0.0464 | 0.534 | 1.62 | 1.33 |
| 9 | 33.1 | 0.687 | 0.0936 | 0.219 | 0.0445 | 0.416 | 1.58 | 1.37 |
| 10 | 32.7 | 0.569 | 0.0779 | 0.353 | 0.0471 | 0.366 | 1.52 | 1.44 |
| 11 | 27.7 | 0.676 | 0.0937 | 0.231 | 0.0429 | 0.368 | 1.49 | 1.45 |
| 12 | 25.1 | 0.692 | 0.103 | 0.205 | 0.0351 | 0.381 | 1.49 | 1.49 |
| 13 | 26.0 | 0.699 | 0.0975 | 0.204 | 0.0323 | 0.412 | 1.49 | 1.52 |
| 14 | 29.5 | 0.726 | 0.0893 | 0.185 | 0.0288 | 0.406 | 1.55 | 1.57 |
| 15 | 31.2 | 0.678 | 0.0842 | 0.238 | 0.0291 | 0.376 | 1.64 | 1.70 |
| 16 | 53.9 | 0.783 | 0.0474 | 0.170 | 0.0562 | 0.234 | 1.97 | 1.77 |
| 17 | 46.0 | 0.718 | 0.0341 | 0.247 | 0.0262 | 0.347 | 1.98 | 1.75 |
| 18 | 50.0 | 0.725 | 0.0295 | 0.246 | 0.0261 | 0.330 | 1.92 | 1.81 |
| 19 | 52.5 | 0.733 | 0.0202 | 0.247 | 0.0285 | 0.240 | 1.98 | 1.85 |
| 20 | 54.2 | 0.670 | 0.0166 | 0.314 | 0.0201 | 0.331 | 2.23 | 2.19 |
| 21 | 57.3 | 0.675 | 0.0128 | 0.312 | 0.0171 | 0.402 | 2.27 | 2.24 |
| 22 | 63.6 | 0.634 | 0.0110 | 0.355 | 0.0111 | 0.637 | 2.34 | 2.37 |
| 23 | 70.9 | 0.641 | 0.00986 | 0.349 | 0.00837 | 0.853 | 2.41 | 2.34 |
| 24 | 77.0 | 0.552 | 0.00691 | 0.441 | 0.00921 | 0.887 | 2.26 | 2.33 |
| 25 | 83.9 | 0.553 | 0.00564 | 0.441 | 0.0118 | 0.840 | 2.29 | 2.36 |
| 26 | 85.3 | 0.432 | 0.00395 | 0.564 | 0.0171 | 0.610 | 2.11 | 2.38 |
| 27 | 62.9 | 0.338 | 0.00139 | 0.660 | 0.0250 | 0.209 | 1.41 | 2.25 |

## h. Anomalies

- the mask needs a scale of 26.7 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.499
- validation_kl ends +14.6% above its best (step 850)
