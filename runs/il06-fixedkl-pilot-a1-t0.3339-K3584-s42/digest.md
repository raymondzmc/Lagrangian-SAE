# Digest: il06-fixedkl-pilot-a1-t0.3339-K3584-s42

## a. Header

- run: il06-fixedkl-pilot-a1-t0.3339-K3584-s42
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 3ea957c543
- model: Qwen/Qwen3-0.6B; K = nan neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller at the 128 target (0.3339, the tuned top-k validation KL at 128 a layer), thresholds starting from 128 a layer
- config diff from the parent:
  - objective.terms: [{'count': 'active', 'target': 0.4277, 'sense': 'lower', ... -> [{'count': 'active', 'target': 0.3339, 'sense': 'lower', ...
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the 128 target.

**Predictions**

- pass: validation KL within 2% of 0.3339 (0.3272 to 0.3406) and the count within 10% of step 2's 83.1 a layer (74.8 to 91.4)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end

## c. Health flags

- reached the count: no (active_count 2528 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.313 against train_kl_window_mean 0.326 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.331 | 0.334 [-0.8%] | - | 0.426 [-22.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.44 | 0.318 [+1923.5%] | - | 5.83 [+10.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.317 | 0.318 [-0.5%] | - | 0.418 [-24.3%] |
| active_count, final step (neurons per token; nearer K is better) | 2528 | 3584 | - | 1152 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 390: spike: one training batch at 1.09 nats against a mean of 0.381 before it
- step 850: spike: one training batch at 1.22 nats against a mean of 0.385 before it
- step 1300: best validation_kl on the probe batch: 0.291 nats
- step 1600: spike: one training batch at 0.867 nats against a mean of 0.309 before it
- step 2050: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2650: output_share_from_bypass at 90% of its final value
- step 4550: selection numbers at 90% of their final movement
- step 5000: multiplier within 1% of its final value (0.000201) from here on
- step 5000: kept set never stops changing (final rate 0.226 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000100)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.00749 | 0 | 0 |
| 10 | 1.45 | 1.22 | 4280 | 2.07e-05 | 0.000966 | 0.00654 | 0.164 | 0.00318 |
| 20 | 0.850 | 0.883 | 4300 | 0 | 0.00248 | 0.00651 | 0.389 | 0.00699 |
| 40 | 0.565 | 0.607 | 4440 | 0 | 0.00597 | 0.00630 | 0.798 | 0.0118 |
| 60 | 0.489 | 0.513 | 4480 | 0 | 0.00994 | 0.00625 | 1.19 | 0.0142 |
| 120 | 0.441 | 0.456 | 4790 | 0 | 0.0269 | 0.00584 | 2.71 | 0.0201 |
| 220 | 0.416 | 0.444 | 5190 | 0 | 0.0531 | 0.00540 | 4.49 | 0.0256 |
| 420 | 0.458 | 0.460 | 6460 | 0 | 0.102 | 0.00434 | 7.48 | 0.0355 |
| 800 | 0.334 | 0.385 | 7940 | 0 | 0.182 | 0.00353 | 10.4 | 0.0395 |
| 1450 | 0.297 | 0.324 | 9380 | 1.06e-05 | 0.253 | 0.00298 | 13.4 | 0.0455 |
| 2700 | 0.318 | 0.326 | 4670 | 6.37e-05 | 0.148 | 0.00599 | 16.1 | 0.0549 |
| 5000 | 0.317 | 0.332 | 2530 | 0.000201 | 0.387 | 0.0111 | 16.9 | 0.0607 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 91.8 | 0.479 | 0.326 | 0.195 | 0.0857 | 0.154 | 2.74 | 2.15 |
| 1 | 66.1 | 0.440 | 0.303 | 0.257 | 0.0734 | 0.331 | 3.18 | 2.50 |
| 2 | 62.7 | 0.466 | 0.300 | 0.234 | 0.0711 | 0.365 | 3.34 | 2.62 |
| 3 | 58.2 | 0.538 | 0.259 | 0.203 | 0.0693 | 0.389 | 3.34 | 2.71 |
| 4 | 58.4 | 0.599 | 0.257 | 0.144 | 0.0658 | 0.436 | 3.29 | 2.76 |
| 5 | 67.0 | 0.598 | 0.260 | 0.142 | 0.0628 | 0.431 | 3.28 | 2.72 |
| 6 | 69.1 | 0.651 | 0.248 | 0.100 | 0.0551 | 0.456 | 3.44 | 2.80 |
| 7 | 60.5 | 0.636 | 0.236 | 0.128 | 0.0427 | 0.465 | 3.39 | 2.84 |
| 8 | 63.0 | 0.638 | 0.234 | 0.128 | 0.0365 | 0.480 | 3.43 | 2.83 |
| 9 | 64.5 | 0.623 | 0.217 | 0.160 | 0.0340 | 0.420 | 3.27 | 2.86 |
| 10 | 69.9 | 0.573 | 0.202 | 0.225 | 0.0367 | 0.349 | 3.19 | 2.89 |
| 11 | 66.1 | 0.633 | 0.205 | 0.162 | 0.0325 | 0.346 | 3.24 | 2.89 |
| 12 | 64.5 | 0.623 | 0.203 | 0.174 | 0.0309 | 0.362 | 3.26 | 2.90 |
| 13 | 64.6 | 0.638 | 0.199 | 0.163 | 0.0248 | 0.418 | 3.29 | 2.95 |
| 14 | 73.2 | 0.653 | 0.184 | 0.163 | 0.0274 | 0.412 | 3.26 | 2.99 |
| 15 | 74.8 | 0.618 | 0.171 | 0.211 | 0.0325 | 0.368 | 3.23 | 3.06 |
| 16 | 104 | 0.717 | 0.121 | 0.162 | 0.0392 | 0.220 | 3.11 | 3.15 |
| 17 | 94.6 | 0.712 | 0.106 | 0.182 | 0.0269 | 0.322 | 3.26 | 3.18 |
| 18 | 105 | 0.719 | 0.0970 | 0.184 | 0.0268 | 0.275 | 3.26 | 3.26 |
| 19 | 119 | 0.725 | 0.0730 | 0.203 | 0.0311 | 0.201 | 3.14 | 3.33 |
| 20 | 119 | 0.695 | 0.0605 | 0.245 | 0.0234 | 0.231 | 3.06 | 3.34 |
| 21 | 121 | 0.678 | 0.0425 | 0.279 | 0.0197 | 0.255 | 3.01 | 3.32 |
| 22 | 120 | 0.641 | 0.0371 | 0.322 | 0.0129 | 0.484 | 3.06 | 3.27 |
| 23 | 120 | 0.662 | 0.0344 | 0.304 | 0.0110 | 0.632 | 3.17 | 3.23 |
| 24 | 128 | 0.609 | 0.0267 | 0.364 | 0.00952 | 0.655 | 3.17 | 3.26 |
| 25 | 144 | 0.629 | 0.0283 | 0.343 | 0.0102 | 0.591 | 3.18 | 3.32 |
| 26 | 157 | 0.634 | 0.0263 | 0.340 | 0.0171 | 0.381 | 3.01 | 3.39 |
| 27 | 122 | 0.425 | 0.0107 | 0.564 | 0.0298 | 0.398 | 2.35 | 3.25 |

## h. Anomalies

- the mask needs a scale of 120 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.501
- validation_kl ends +8.8% above its best (step 1300)
