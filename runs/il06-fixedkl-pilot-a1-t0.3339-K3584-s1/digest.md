# Digest: il06-fixedkl-pilot-a1-t0.3339-K3584-s1

## a. Header

- run: il06-fixedkl-pilot-a1-t0.3339-K3584-s1
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 3ea957c543
- model: Qwen/Qwen3-0.6B; K = nan neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller at the 128 target (0.3339, the tuned top-k validation KL at 128 a layer), thresholds starting from 128 a layer, seed 1 (data order 1)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - objective.terms: [{'count': 'active', 'target': 0.4277, 'sense': 'lower', ... -> [{'count': 'active', 'target': 0.3339, 'sense': 'lower', ...
  - run.seed: 42 -> 1
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Attempt 1 passed at the 64 target (validation KL 0.4258 at 41.5 a layer against 0.4277 and 39.5). The same controller
should meet the 128 target.

**Predictions**

- pass: validation KL within 2% of 0.3339 (0.3272 to 0.3406) and the count within 10% of step 2's 83.1 a layer (74.8 to 91.4)
- the count rises above its start early (as in attempt 1, to about 3 times) and comes down; still falling at the end

## c. Health flags

- reached the count: no (active_count 2661 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.36% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.319 against train_kl_window_mean 0.323 over the last 10% of steps (-1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.326 | 0.334 [-2.5%] | - | 0.426 [-23.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.08 | 0.318 [+1809.8%] | - | 5.83 [+4.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.320 | 0.318 [+0.6%] | - | 0.418 [-23.4%] |
| active_count, final step (neurons per token; nearer K is better) | 2661 | 3584 | - | 1152 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: spike: one training batch at 1.58 nats against a mean of 0.410 before it
- step 1100: spike: one training batch at 1.35 nats against a mean of 0.352 before it
- step 1300: spike: one training batch at 1.27 nats against a mean of 0.330 before it
- step 1400: best validation_kl on the probe batch: 0.299 nats
- step 2100: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 2650: output_share_from_bypass at 90% of its final value
- step 4500: selection numbers at 90% of their final movement
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: multiplier within 1% of its final value (0.000180) from here on
- step 5000: kept set never stops changing (final rate 0.225 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.93 | - | 3700 | - | 0 | 0.00757 | 0 | 0 |
| 10 | 1.44 | 1.26 | 4190 | 2.05e-05 | 0.000929 | 0.00668 | 0.149 | 0.00293 |
| 20 | 0.745 | 0.903 | 4160 | 0 | 0.00239 | 0.00673 | 0.363 | 0.00650 |
| 40 | 0.563 | 0.602 | 4400 | 0 | 0.00571 | 0.00636 | 0.749 | 0.0113 |
| 60 | 0.512 | 0.525 | 4420 | 0 | 0.00934 | 0.00633 | 1.10 | 0.0136 |
| 120 | 0.461 | 0.464 | 4620 | 0 | 0.0259 | 0.00606 | 2.64 | 0.0197 |
| 220 | 0.403 | 0.427 | 5160 | 0 | 0.0507 | 0.00543 | 4.32 | 0.0245 |
| 420 | 0.399 | 0.407 | 5990 | 0 | 0.0964 | 0.00467 | 6.77 | 0.0306 |
| 800 | 0.349 | 0.353 | 7560 | 0 | 0.177 | 0.00371 | 9.70 | 0.0374 |
| 1450 | 0.361 | 0.351 | 9340 | 1.33e-05 | 0.259 | 0.00300 | 13.1 | 0.0448 |
| 2700 | 0.320 | 0.313 | 4860 | 9.84e-05 | 0.138 | 0.00577 | 15.8 | 0.0539 |
| 5000 | 0.320 | 0.330 | 2660 | 0.000180 | 0.347 | 0.0105 | 16.5 | 0.0596 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 101 | 0.475 | 0.333 | 0.192 | 0.0871 | 0.125 | 2.75 | 2.13 |
| 1 | 71.0 | 0.442 | 0.298 | 0.260 | 0.0697 | 0.288 | 3.09 | 2.39 |
| 2 | 66.8 | 0.463 | 0.292 | 0.246 | 0.0742 | 0.324 | 3.30 | 2.52 |
| 3 | 61.6 | 0.539 | 0.257 | 0.203 | 0.0688 | 0.344 | 3.29 | 2.63 |
| 4 | 62.6 | 0.597 | 0.258 | 0.145 | 0.0634 | 0.394 | 3.24 | 2.67 |
| 5 | 70.8 | 0.603 | 0.256 | 0.141 | 0.0598 | 0.391 | 3.21 | 2.61 |
| 6 | 72.6 | 0.651 | 0.247 | 0.102 | 0.0558 | 0.417 | 3.37 | 2.68 |
| 7 | 63.1 | 0.636 | 0.237 | 0.128 | 0.0403 | 0.427 | 3.32 | 2.71 |
| 8 | 65.3 | 0.640 | 0.234 | 0.126 | 0.0354 | 0.443 | 3.37 | 2.69 |
| 9 | 67.5 | 0.628 | 0.212 | 0.160 | 0.0321 | 0.387 | 3.19 | 2.72 |
| 10 | 74.2 | 0.578 | 0.198 | 0.224 | 0.0357 | 0.317 | 3.12 | 2.74 |
| 11 | 71.0 | 0.638 | 0.201 | 0.161 | 0.0311 | 0.319 | 3.14 | 2.74 |
| 12 | 69.9 | 0.629 | 0.196 | 0.175 | 0.0295 | 0.330 | 3.16 | 2.75 |
| 13 | 68.8 | 0.642 | 0.196 | 0.162 | 0.0245 | 0.386 | 3.17 | 2.80 |
| 14 | 77.3 | 0.656 | 0.181 | 0.163 | 0.0265 | 0.378 | 3.11 | 2.82 |
| 15 | 79.5 | 0.622 | 0.168 | 0.210 | 0.0318 | 0.336 | 3.12 | 2.91 |
| 16 | 112 | 0.723 | 0.118 | 0.159 | 0.0379 | 0.199 | 3.02 | 3.03 |
| 17 | 99.9 | 0.714 | 0.105 | 0.181 | 0.0258 | 0.291 | 3.21 | 3.06 |
| 18 | 111 | 0.725 | 0.0952 | 0.179 | 0.0254 | 0.245 | 3.18 | 3.13 |
| 19 | 128 | 0.728 | 0.0723 | 0.200 | 0.0296 | 0.188 | 3.08 | 3.22 |
| 20 | 126 | 0.698 | 0.0595 | 0.243 | 0.0227 | 0.207 | 3.00 | 3.24 |
| 21 | 127 | 0.681 | 0.0419 | 0.277 | 0.0185 | 0.226 | 2.97 | 3.22 |
| 22 | 123 | 0.639 | 0.0366 | 0.324 | 0.0127 | 0.426 | 3.04 | 3.18 |
| 23 | 124 | 0.663 | 0.0337 | 0.303 | 0.0111 | 0.566 | 3.14 | 3.16 |
| 24 | 131 | 0.609 | 0.0263 | 0.365 | 0.00987 | 0.581 | 3.14 | 3.18 |
| 25 | 148 | 0.634 | 0.0282 | 0.338 | 0.00976 | 0.520 | 3.16 | 3.27 |
| 26 | 162 | 0.634 | 0.0259 | 0.341 | 0.0165 | 0.316 | 2.98 | 3.34 |
| 27 | 124 | 0.426 | 0.0106 | 0.563 | 0.0295 | 0.334 | 2.32 | 3.23 |

## h. Anomalies

- the mask needs a scale of 106 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.498
- validation_kl ends +7.0% above its best (step 1400)
