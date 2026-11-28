# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s1

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s1
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

The cut-off baseline's second and third seed at 64 a layer, at 1e-4 (the rate both other arms use on this model; if the grid on seed 42 picks another rate for this arm, these two are run again at it).

**Predictions**

- within 3% of seed 42
- between this seed's top-k with the correction and the kept form

## c. Health flags

- reached the count: no (active_count 2776 against K 1792, +54.9%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.51% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.324 against train_kl_window_mean 0.334 over the last 10% of steps (-3.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.400 | 0.436 [-8.2%] | - | 0.364 [+9.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.388 | 0.428 [-9.5%] | - | 0.360 [+7.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.320 | 0.428 [-25.2%] | - | 0.360 [-11.0%] |
| active_count, final step (neurons per token; nearer K is better) | 2776 | 1792 | - | 1787 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1500: spike: one training batch at 1.39 nats against a mean of 0.519 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: spike: one training batch at 1.18 nats against a mean of 0.422 before it
- step 2250: bypass matrix at 90% of its final norm
- step 3700: spike: one training batch at 1.28 nats against a mean of 0.355 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.319 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.209 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.11 | - | 1930 | 0.669 | 0 | 0 |
| 10 | 2.15 | 2.26 | 2290 | 0.661 | 0.152 | 0.00324 |
| 20 | 1.64 | 1.51 | 2410 | 0.653 | 0.384 | 0.00754 |
| 40 | 1.21 | 0.890 | 2500 | 0.645 | 0.789 | 0.0134 |
| 60 | 1.12 | 0.746 | 2540 | 0.638 | 1.11 | 0.0157 |
| 120 | 0.635 | 0.640 | 2430 | 0.654 | 2.41 | 0.0221 |
| 220 | 0.545 | 0.569 | 2530 | 0.637 | 3.88 | 0.0264 |
| 420 | 0.535 | 0.587 | 2740 | 0.611 | 6.17 | 0.0330 |
| 800 | 0.465 | 0.469 | 2840 | 0.593 | 8.88 | 0.0394 |
| 1450 | 0.506 | 0.519 | 2980 | 0.575 | 12.3 | 0.0496 |
| 2700 | 0.363 | 0.367 | 3020 | 0.564 | 15.6 | 0.0564 |
| 5000 | 0.320 | 0.337 | 2780 | 0.589 | 16.4 | 0.0595 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 63.5 | 0.497 | 0.293 | 0.210 | 0.0789 | 2.01 | 1.65 |
| 1 | 80.1 | 0.450 | 0.273 | 0.277 | 0.0663 | 2.69 | 2.13 |
| 2 | 77.7 | 0.465 | 0.280 | 0.254 | 0.0744 | 3.03 | 2.40 |
| 3 | 77.8 | 0.544 | 0.245 | 0.211 | 0.0647 | 3.02 | 2.52 |
| 4 | 87.6 | 0.608 | 0.242 | 0.150 | 0.0593 | 3.15 | 2.51 |
| 5 | 87.8 | 0.613 | 0.242 | 0.144 | 0.0579 | 3.08 | 2.46 |
| 6 | 90.8 | 0.663 | 0.234 | 0.104 | 0.0511 | 3.23 | 2.52 |
| 7 | 81.6 | 0.657 | 0.218 | 0.126 | 0.0386 | 3.18 | 2.54 |
| 8 | 80.6 | 0.656 | 0.217 | 0.127 | 0.0341 | 3.24 | 2.52 |
| 9 | 75.6 | 0.639 | 0.200 | 0.161 | 0.0321 | 3.09 | 2.55 |
| 10 | 74.3 | 0.582 | 0.188 | 0.230 | 0.0360 | 2.99 | 2.61 |
| 11 | 75.2 | 0.642 | 0.195 | 0.163 | 0.0311 | 3.04 | 2.66 |
| 12 | 75.6 | 0.636 | 0.190 | 0.174 | 0.0277 | 3.04 | 2.68 |
| 13 | 80.4 | 0.649 | 0.187 | 0.163 | 0.0237 | 3.11 | 2.76 |
| 14 | 84.0 | 0.659 | 0.177 | 0.164 | 0.0243 | 3.11 | 2.81 |
| 15 | 82.0 | 0.622 | 0.166 | 0.212 | 0.0295 | 3.07 | 2.96 |
| 16 | 85.2 | 0.704 | 0.126 | 0.170 | 0.0394 | 3.15 | 3.12 |
| 17 | 91.3 | 0.705 | 0.104 | 0.191 | 0.0268 | 3.40 | 3.18 |
| 18 | 92.6 | 0.709 | 0.0994 | 0.192 | 0.0288 | 3.38 | 3.30 |
| 19 | 87.6 | 0.702 | 0.0784 | 0.219 | 0.0371 | 3.24 | 3.44 |
| 20 | 97.5 | 0.675 | 0.0640 | 0.261 | 0.0275 | 3.25 | 3.47 |
| 21 | 103 | 0.662 | 0.0466 | 0.292 | 0.0226 | 3.19 | 3.47 |
| 22 | 134 | 0.628 | 0.0389 | 0.333 | 0.0134 | 3.24 | 3.41 |
| 23 | 152 | 0.656 | 0.0357 | 0.308 | 0.0102 | 3.34 | 3.35 |
| 24 | 171 | 0.602 | 0.0276 | 0.370 | 0.00859 | 3.32 | 3.36 |
| 25 | 190 | 0.625 | 0.0295 | 0.346 | 0.00864 | 3.36 | 3.46 |
| 26 | 181 | 0.629 | 0.0263 | 0.345 | 0.0163 | 3.18 | 3.57 |
| 27 | 117 | 0.431 | 0.0117 | 0.558 | 0.0294 | 2.34 | 3.50 |

## h. Anomalies

- the mask needs a scale of 1.30 on its selection numbers to keep exactly K
