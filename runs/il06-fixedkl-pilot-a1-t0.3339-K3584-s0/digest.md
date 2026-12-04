# Digest: il06-fixedkl-pilot-a1-t0.3339-K3584-s0

## a. Header

- run: il06-fixedkl-pilot-a1-t0.3339-K3584-s0
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 3ea957c543
- model: Qwen/Qwen3-0.6B; K = nan neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller at the 128 target (0.3339, the tuned top-k validation KL at 128 a layer), thresholds starting from 128 a layer, seed 0 (data order 0)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - objective.terms: [{'count': 'active', 'target': 0.4277, 'sense': 'lower', ... -> [{'count': 'active', 'target': 0.3339, 'sense': 'lower', ...
  - run.seed: 42 -> 0
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the 128 target.

**Predictions**

- pass: validation KL within 2% of 0.3339 (0.3272 to 0.3406) and the count within 10% of step 2's 83.1 a layer (74.8 to 91.4)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end

## c. Health flags

- reached the count: no (active_count 2530 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 19 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.323 against train_kl_window_mean 0.336 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.341 | 0.334 [+2.2%] | - | 0.426 [-19.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.39 | 0.318 [+1907.9%] | - | 5.83 [+9.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.326 | 0.318 [+2.6%] | - | 0.418 [-22.0%] |
| active_count, final step (neurons per token; nearer K is better) | 2530 | 3584 | - | 1152 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1100: spike: one training batch at 1.30 nats against a mean of 0.337 before it
- step 1650: spike: one training batch at 1.31 nats against a mean of 0.328 before it
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: best validation_kl on the probe batch: 0.294 nats
- step 2150: bypass matrix at 90% of its final norm
- step 2550: output_share_from_bypass at 90% of its final value
- step 2700: spike: one training batch at 2.17 nats against a mean of 0.377 before it
- step 4600: selection numbers at 90% of their final movement
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: multiplier within 1% of its final value (0.000184) from here on
- step 5000: kept set never stops changing (final rate 0.227 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.94 | - | 3690 | - | 0 | 0.00760 | 0 | 0 |
| 10 | 1.39 | 1.32 | 4140 | 1.63e-05 | 0.000933 | 0.00677 | 0.147 | 0.00288 |
| 20 | 0.887 | 0.913 | 4320 | 0 | 0.00241 | 0.00649 | 0.361 | 0.00632 |
| 40 | 0.573 | 0.612 | 4390 | 0 | 0.00584 | 0.00638 | 0.747 | 0.0112 |
| 60 | 0.507 | 0.531 | 4410 | 0 | 0.00963 | 0.00635 | 1.11 | 0.0135 |
| 120 | 0.441 | 0.468 | 4610 | 0 | 0.0262 | 0.00607 | 2.53 | 0.0190 |
| 220 | 0.397 | 0.411 | 4980 | 0 | 0.0515 | 0.00562 | 4.22 | 0.0242 |
| 420 | 0.357 | 0.361 | 5870 | 0 | 0.0977 | 0.00477 | 6.44 | 0.0295 |
| 800 | 0.342 | 0.331 | 7490 | 2.33e-06 | 0.182 | 0.00374 | 9.24 | 0.0355 |
| 1450 | 0.324 | 0.337 | 9770 | 1.85e-05 | 0.270 | 0.00286 | 13.7 | 0.0472 |
| 2700 | 0.344 | 0.392 | 4320 | 1.92e-05 | 0.165 | 0.00648 | 16.4 | 0.0557 |
| 5000 | 0.326 | 0.335 | 2530 | 0.000184 | 0.371 | 0.0111 | 17.0 | 0.0605 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 94.5 | 0.497 | 0.302 | 0.201 | 0.0840 | 0.144 | 2.33 | 1.88 |
| 1 | 69.4 | 0.434 | 0.305 | 0.261 | 0.0881 | 0.308 | 3.16 | 2.53 |
| 2 | 65.4 | 0.468 | 0.316 | 0.216 | 0.0864 | 0.345 | 3.39 | 2.74 |
| 3 | 59.5 | 0.531 | 0.265 | 0.204 | 0.0770 | 0.366 | 3.43 | 2.90 |
| 4 | 59.3 | 0.592 | 0.262 | 0.146 | 0.0783 | 0.413 | 3.36 | 2.95 |
| 5 | 67.8 | 0.591 | 0.260 | 0.149 | 0.0743 | 0.409 | 3.31 | 2.90 |
| 6 | 70.0 | 0.641 | 0.256 | 0.104 | 0.0650 | 0.433 | 3.51 | 3.00 |
| 7 | 61.4 | 0.628 | 0.239 | 0.133 | 0.0471 | 0.441 | 3.44 | 3.03 |
| 8 | 63.8 | 0.629 | 0.239 | 0.132 | 0.0498 | 0.456 | 3.49 | 3.00 |
| 9 | 64.8 | 0.619 | 0.219 | 0.162 | 0.0384 | 0.401 | 3.38 | 2.99 |
| 10 | 70.8 | 0.575 | 0.200 | 0.226 | 0.0384 | 0.333 | 3.26 | 3.01 |
| 11 | 66.5 | 0.633 | 0.203 | 0.164 | 0.0320 | 0.336 | 3.27 | 2.99 |
| 12 | 65.5 | 0.623 | 0.201 | 0.177 | 0.0317 | 0.350 | 3.29 | 3.00 |
| 13 | 64.9 | 0.638 | 0.200 | 0.162 | 0.0259 | 0.408 | 3.30 | 3.04 |
| 14 | 72.6 | 0.653 | 0.185 | 0.162 | 0.0278 | 0.400 | 3.24 | 3.07 |
| 15 | 75.4 | 0.623 | 0.172 | 0.204 | 0.0329 | 0.354 | 3.26 | 3.13 |
| 16 | 105 | 0.722 | 0.121 | 0.157 | 0.0408 | 0.218 | 3.22 | 3.22 |
| 17 | 95.3 | 0.711 | 0.106 | 0.183 | 0.0270 | 0.315 | 3.35 | 3.29 |
| 18 | 105 | 0.723 | 0.0950 | 0.182 | 0.0275 | 0.271 | 3.34 | 3.30 |
| 19 | 117 | 0.723 | 0.0727 | 0.205 | 0.0326 | 0.201 | 3.19 | 3.40 |
| 20 | 117 | 0.696 | 0.0596 | 0.244 | 0.0239 | 0.235 | 3.11 | 3.39 |
| 21 | 120 | 0.678 | 0.0424 | 0.280 | 0.0197 | 0.253 | 3.04 | 3.36 |
| 22 | 119 | 0.638 | 0.0374 | 0.325 | 0.0130 | 0.468 | 3.11 | 3.30 |
| 23 | 120 | 0.657 | 0.0342 | 0.309 | 0.0117 | 0.604 | 3.18 | 3.28 |
| 24 | 126 | 0.603 | 0.0268 | 0.370 | 0.0102 | 0.623 | 3.19 | 3.29 |
| 25 | 142 | 0.629 | 0.0285 | 0.343 | 0.0103 | 0.571 | 3.20 | 3.36 |
| 26 | 153 | 0.631 | 0.0268 | 0.343 | 0.0176 | 0.362 | 3.03 | 3.41 |
| 27 | 119 | 0.427 | 0.0106 | 0.563 | 0.0309 | 0.377 | 2.37 | 3.30 |

## h. Anomalies

- the mask needs a scale of 124 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.502
- validation_kl ends +11.2% above its best (step 2050)
