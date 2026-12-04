# Digest: il06-fixedkl-pilot-a1-t0.4277-K1792-s0

## a. Header

- run: il06-fixedkl-pilot-a1-t0.4277-K1792-s0
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 3ea957c543
- model: Qwen/Qwen3-0.6B; K = nan neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller unchanged, seed 0 (data order 0)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the same target on another seed.

**Predictions**

- pass: validation KL within 2% of 0.4277 (0.4191 to 0.4363) and the count within 10% of step 2's 39.5 a layer (35.6 to 43.5)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end

## c. Health flags

- reached the count: no (active_count 1201 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.19% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.417 against train_kl_window_mean 0.427 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.432 | 0.428 [+0.9%] | - | 0.426 [+1.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.20 | 0.415 [+1396.0%] | - | 5.83 [+6.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.415 | 0.415 [+0.1%] | - | 0.418 [-0.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1201 | 1792 | - | 1152 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1350: best validation_kl on the probe batch: 0.361 nats
- step 1500: spike: one training batch at 1.29 nats against a mean of 0.419 before it
- step 1850: spike: one training batch at 1.22 nats against a mean of 0.435 before it
- step 2100: spike: one training batch at 1.14 nats against a mean of 0.406 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 3000: output_share_from_bypass at 90% of its final value
- step 4200: selection numbers at 90% of their final movement
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: multiplier within 1% of its final value (0.000252) from here on
- step 5000: kept set never stops changing (final rate 0.237 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 1970 | - | 0 | 0.0142 | 0 | 0 |
| 10 | 2.27 | 2.17 | 2360 | 0 | 0.000946 | 0.0119 | 0.164 | 0.00351 |
| 20 | 1.35 | 1.46 | 2450 | 0 | 0.00252 | 0.0114 | 0.412 | 0.00805 |
| 40 | 0.782 | 0.936 | 2540 | 0 | 0.00615 | 0.0110 | 0.844 | 0.0140 |
| 60 | 0.709 | 0.751 | 2540 | 0 | 0.0103 | 0.0110 | 1.24 | 0.0170 |
| 120 | 0.588 | 0.615 | 2670 | 0 | 0.0261 | 0.0105 | 2.54 | 0.0214 |
| 220 | 0.512 | 0.523 | 2900 | 0 | 0.0506 | 0.00964 | 4.13 | 0.0262 |
| 420 | 0.450 | 0.450 | 3430 | 0 | 0.0965 | 0.00815 | 6.28 | 0.0313 |
| 800 | 0.399 | 0.392 | 4240 | 4.13e-05 | 0.161 | 0.00660 | 9.03 | 0.0369 |
| 1450 | 0.391 | 0.419 | 3850 | 0.000107 | 0.148 | 0.00727 | 13.0 | 0.0470 |
| 2700 | 0.416 | 0.432 | 2330 | 0.000136 | 0.190 | 0.0120 | 16.5 | 0.0582 |
| 5000 | 0.415 | 0.420 | 1200 | 0.000252 | 0.389 | 0.0233 | 17.5 | 0.0666 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 43.6 | 0.463 | 0.334 | 0.204 | 0.0839 | 0.179 | 2.51 | 2.08 |
| 1 | 31.3 | 0.415 | 0.316 | 0.270 | 0.0812 | 0.381 | 3.11 | 2.49 |
| 2 | 31.1 | 0.449 | 0.326 | 0.225 | 0.0864 | 0.426 | 3.38 | 2.76 |
| 3 | 28.3 | 0.520 | 0.268 | 0.212 | 0.0804 | 0.435 | 3.41 | 2.84 |
| 4 | 30.3 | 0.585 | 0.265 | 0.150 | 0.0741 | 0.499 | 3.32 | 2.88 |
| 5 | 34.1 | 0.578 | 0.269 | 0.153 | 0.0674 | 0.480 | 3.27 | 2.80 |
| 6 | 35.9 | 0.633 | 0.259 | 0.109 | 0.0650 | 0.503 | 3.44 | 2.87 |
| 7 | 30.3 | 0.616 | 0.250 | 0.134 | 0.0475 | 0.513 | 3.38 | 2.91 |
| 8 | 30.1 | 0.609 | 0.253 | 0.138 | 0.0429 | 0.498 | 3.42 | 2.88 |
| 9 | 26.8 | 0.587 | 0.235 | 0.178 | 0.0432 | 0.395 | 3.29 | 2.90 |
| 10 | 26.1 | 0.527 | 0.219 | 0.254 | 0.0459 | 0.340 | 3.21 | 2.96 |
| 11 | 21.5 | 0.558 | 0.244 | 0.198 | 0.0394 | 0.347 | 3.24 | 2.98 |
| 12 | 20.1 | 0.550 | 0.242 | 0.208 | 0.0364 | 0.360 | 3.26 | 3.00 |
| 13 | 20.7 | 0.572 | 0.235 | 0.192 | 0.0303 | 0.415 | 3.31 | 3.07 |
| 14 | 23.2 | 0.586 | 0.220 | 0.194 | 0.0316 | 0.394 | 3.32 | 3.11 |
| 15 | 25.6 | 0.558 | 0.200 | 0.242 | 0.0389 | 0.356 | 3.30 | 3.22 |
| 16 | 43.0 | 0.677 | 0.140 | 0.183 | 0.0549 | 0.213 | 3.35 | 3.34 |
| 17 | 40.2 | 0.683 | 0.116 | 0.202 | 0.0354 | 0.304 | 3.54 | 3.40 |
| 18 | 45.0 | 0.687 | 0.111 | 0.203 | 0.0365 | 0.250 | 3.50 | 3.50 |
| 19 | 52.7 | 0.689 | 0.0856 | 0.226 | 0.0432 | 0.201 | 3.41 | 3.62 |
| 20 | 56.5 | 0.664 | 0.0700 | 0.266 | 0.0344 | 0.215 | 3.37 | 3.64 |
| 21 | 56.9 | 0.650 | 0.0508 | 0.299 | 0.0298 | 0.209 | 3.32 | 3.65 |
| 22 | 62.3 | 0.615 | 0.0445 | 0.341 | 0.0211 | 0.423 | 3.37 | 3.60 |
| 23 | 66.4 | 0.637 | 0.0408 | 0.322 | 0.0172 | 0.582 | 3.43 | 3.57 |
| 24 | 73.1 | 0.583 | 0.0316 | 0.385 | 0.0149 | 0.649 | 3.42 | 3.58 |
| 25 | 84.0 | 0.600 | 0.0331 | 0.367 | 0.0159 | 0.655 | 3.46 | 3.65 |
| 26 | 90.3 | 0.603 | 0.0292 | 0.368 | 0.0254 | 0.409 | 3.29 | 3.73 |
| 27 | 71.6 | 0.423 | 0.0121 | 0.565 | 0.0343 | 0.250 | 2.50 | 3.64 |

## h. Anomalies

- the mask needs a scale of 64.4 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.503
- validation_kl ends +15.1% above its best (step 1350)
