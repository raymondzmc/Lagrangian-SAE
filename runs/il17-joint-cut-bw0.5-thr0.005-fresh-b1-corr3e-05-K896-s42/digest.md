# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
- git commit: 32ca485626
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 32 neurons a layer on average (K = 896); the rate 3e-5 is not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 896.0, 'sense': 'upper', '...
  - trainable.mask.initial_active: 1792.0 -> 896.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B at the correction's rate best on validation (3e-5 at 64 and at 128 on seed 42: 0.4727 and 0.3487, 13.7% and 13.9% below top-k with the correction). 32 a layer, seed 42.

**Predictions**

- below this seed's top-k with the correction; by 10% to 17%
- the count ends within 1% of K
- under-trained

## c. Health flags

- reached the count: no (active_count 873.0 against K 896.0, -2.6%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.87% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.625 against train_kl_window_mean 0.635 over the last 10% of steps (-1.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.630 | 0.712 [-11.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.618 | 0.643 [-3.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.620 | 0.643 [-3.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 873.0 | 896.0 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: selection numbers at 90% of their final movement
- step 1700: spike: one training batch at 3.09 nats against a mean of 0.768 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2900: bypass matrix at 90% of its final norm
- step 3400: correction_update_to_weight_ratio under 1e-4 from here on
- step 4600: spike: one training batch at 1.38 nats against a mean of 0.639 before it
- step 4950: best validation_kl on the probe batch: 0.608 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.125) from here on
- step 5000: kept set never stops changing (final rate 0.308 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 8.33 | - | 813 | - | 0 | 0.586 | 0 | 0 |
| 10 | 6.84 | 7.58 | 780 | 0 | 0.000607 | 0.607 | 0.0855 | 0.000669 |
| 20 | 5.50 | 5.46 | 745 | 0.301 | 0.00167 | 0.634 | 0.226 | 0.00181 |
| 40 | 4.31 | 4.15 | 1130 | 0.723 | 0.00455 | 0.620 | 0.437 | 0.00304 |
| 60 | 2.96 | 2.94 | 1370 | 2.26 | 0.0102 | 0.570 | 0.630 | 0.00406 |
| 120 | 1.24 | 1.29 | 1260 | 5.87 | 0.0890 | 0.588 | 1.23 | 0.00662 |
| 220 | 1.18 | 1.32 | 832 | 7.17 | 0.267 | 0.608 | 1.93 | 0.00944 |
| 420 | 0.992 | 1.10 | 791 | 5.80 | 0.312 | 0.589 | 2.93 | 0.0117 |
| 800 | 0.880 | 0.922 | 777 | 2.62 | 0.334 | 0.577 | 4.31 | 0.0137 |
| 1450 | 0.727 | 0.788 | 885 | 0.0758 | 0.331 | 0.566 | 6.04 | 0.0147 |
| 2700 | 0.686 | 0.683 | 855 | 0.345 | 0.360 | 0.547 | 8.09 | 0.0165 |
| 5000 | 0.620 | 0.630 | 873 | 0.125 | 0.359 | 0.524 | 8.99 | 0.0173 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 21.7 | 0.593 | 0.139 | 0.269 | 0.0902 | 0.170 | 0.490 | 0.454 |
| 1 | 22.6 | 0.434 | 0.140 | 0.425 | 0.0550 | 0.242 | 0.767 | 0.775 |
| 2 | 24.3 | 0.580 | 0.148 | 0.272 | 0.0658 | 0.357 | 1.09 | 0.925 |
| 3 | 20.7 | 0.505 | 0.124 | 0.372 | 0.0634 | 0.371 | 1.12 | 1.07 |
| 4 | 24.7 | 0.649 | 0.133 | 0.218 | 0.0715 | 0.417 | 1.44 | 1.06 |
| 5 | 27.5 | 0.703 | 0.123 | 0.174 | 0.0713 | 0.408 | 1.33 | 1.06 |
| 6 | 31.4 | 0.736 | 0.118 | 0.146 | 0.0689 | 0.448 | 1.52 | 1.13 |
| 7 | 25.0 | 0.716 | 0.119 | 0.165 | 0.0503 | 0.455 | 1.51 | 1.20 |
| 8 | 26.5 | 0.734 | 0.110 | 0.156 | 0.0514 | 0.444 | 1.51 | 1.23 |
| 9 | 21.3 | 0.672 | 0.0996 | 0.228 | 0.0505 | 0.342 | 1.48 | 1.30 |
| 10 | 21.9 | 0.551 | 0.0829 | 0.366 | 0.0562 | 0.303 | 1.47 | 1.37 |
| 11 | 17.0 | 0.646 | 0.103 | 0.251 | 0.0463 | 0.306 | 1.35 | 1.41 |
| 12 | 14.8 | 0.655 | 0.116 | 0.228 | 0.0380 | 0.317 | 1.32 | 1.44 |
| 13 | 15.1 | 0.656 | 0.113 | 0.231 | 0.0345 | 0.332 | 1.33 | 1.50 |
| 14 | 17.3 | 0.689 | 0.102 | 0.209 | 0.0322 | 0.333 | 1.39 | 1.54 |
| 15 | 17.2 | 0.632 | 0.0965 | 0.272 | 0.0326 | 0.298 | 1.44 | 1.71 |
| 16 | 46.3 | 0.764 | 0.0508 | 0.185 | 0.0549 | 0.215 | 1.96 | 1.79 |
| 17 | 29.4 | 0.688 | 0.0381 | 0.274 | 0.0305 | 0.267 | 2.05 | 1.77 |
| 18 | 34.1 | 0.695 | 0.0331 | 0.272 | 0.0303 | 0.266 | 2.00 | 1.89 |
| 19 | 41.0 | 0.706 | 0.0241 | 0.270 | 0.0307 | 0.242 | 2.08 | 1.96 |
| 20 | 41.4 | 0.638 | 0.0194 | 0.343 | 0.0222 | 0.264 | 2.33 | 2.34 |
| 21 | 40.6 | 0.641 | 0.0159 | 0.343 | 0.0193 | 0.299 | 2.35 | 2.43 |
| 22 | 39.8 | 0.597 | 0.0131 | 0.390 | 0.0147 | 0.416 | 2.35 | 2.53 |
| 23 | 42.7 | 0.604 | 0.0122 | 0.384 | 0.0120 | 0.574 | 2.49 | 2.49 |
| 24 | 48.2 | 0.514 | 0.00853 | 0.477 | 0.0134 | 0.639 | 2.23 | 2.47 |
| 25 | 55.3 | 0.512 | 0.00685 | 0.481 | 0.0169 | 0.576 | 2.12 | 2.53 |
| 26 | 57.7 | 0.386 | 0.00452 | 0.610 | 0.0217 | 0.367 | 1.84 | 2.49 |
| 27 | 47.5 | 0.285 | 0.00154 | 0.714 | 0.0322 | 0.393 | 1.09 | 2.25 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
