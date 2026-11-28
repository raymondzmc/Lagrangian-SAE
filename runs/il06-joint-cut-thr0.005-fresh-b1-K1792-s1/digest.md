# Digest: il06-joint-cut-thr0.005-fresh-b1-K1792-s1

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K1792-s1
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Confirmation of round 3's kept change at the main setting. At seed 42 the cut-off thresholds were 16.8% below the baseline and 5.9% below the old joint arm.

**Predictions**

- below this seed's baseline (0.4357) by 15% or more: under 0.3703
- below this seed's old joint arm (0.3788) by more than 2.9% (the line for three-seed means)
- the count ends within 1% of K

## c. Health flags

- reached the count: yes (active_count 1787 against K 1792, -0.3%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.29% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.364 against train_kl_window_mean 0.366 over the last 10% of steps (-0.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.364 | 0.436 [-16.4%] | - | 0.379 [-3.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.360 | 0.428 [-16.0%] | - | 0.373 [-3.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.360 | 0.428 [-16.0%] | - | 0.377 [-4.6%] |
| active_count, final step (neurons per token; nearer K is better) | 1787 | 1792 | - | 1796 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 190: spike: one training batch at 1.83 nats against a mean of 0.676 before it
- step 1150: selection numbers at 90% of their final movement
- step 1400: spike: one training batch at 1.62 nats against a mean of 0.518 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.11 nats against a mean of 0.410 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.360 nats
- step 5000: multiplier within 1% of its final value (0.0762) from here on
- step 5000: kept set never stops changing (final rate 0.229 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.11 | - | 1930 | - | 0 | 0.669 | 0 | 0 |
| 10 | 2.20 | 2.26 | 2290 | 0.298 | 0.000848 | 0.660 | 0.151 | 0.00323 |
| 20 | 1.63 | 1.54 | 2450 | 0.716 | 0.00226 | 0.645 | 0.383 | 0.00742 |
| 40 | 1.29 | 0.883 | 2540 | 1.42 | 0.00579 | 0.635 | 0.784 | 0.0131 |
| 60 | 1.17 | 0.751 | 2480 | 2.11 | 0.0135 | 0.645 | 1.10 | 0.0155 |
| 120 | 1.08 | 0.691 | 1960 | 2.96 | 0.0914 | 0.664 | 2.37 | 0.0225 |
| 220 | 2.26 | 0.773 | 2150 | 2.82 | 0.149 | 0.586 | 4.54 | 0.0277 |
| 420 | 0.611 | 0.644 | 1710 | 2.37 | 0.199 | 0.649 | 7.13 | 0.0368 |
| 800 | 0.565 | 0.564 | 1720 | 1.12 | 0.218 | 0.640 | 9.37 | 0.0446 |
| 1450 | 0.498 | 0.544 | 1770 | 0.278 | 0.260 | 0.620 | 12.6 | 0.0520 |
| 2700 | 0.416 | 0.414 | 1770 | 0.0403 | 0.279 | 0.584 | 15.3 | 0.0588 |
| 5000 | 0.360 | 0.369 | 1790 | 0.0762 | 0.272 | 0.552 | 16.2 | 0.0619 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 52.4 | 0.486 | 0.304 | 0.210 | 0.0842 | 0.139 | 2.07 | 1.70 |
| 1 | 40.2 | 0.429 | 0.284 | 0.287 | 0.0808 | 0.266 | 2.58 | 2.05 |
| 2 | 38.1 | 0.443 | 0.289 | 0.268 | 0.0730 | 0.300 | 2.85 | 2.23 |
| 3 | 35.2 | 0.527 | 0.251 | 0.223 | 0.0740 | 0.330 | 2.92 | 2.37 |
| 4 | 38.4 | 0.596 | 0.245 | 0.159 | 0.0642 | 0.362 | 3.06 | 2.38 |
| 5 | 43.0 | 0.594 | 0.250 | 0.156 | 0.0652 | 0.337 | 2.94 | 2.35 |
| 6 | 45.5 | 0.647 | 0.242 | 0.111 | 0.0585 | 0.346 | 3.18 | 2.43 |
| 7 | 40.7 | 0.633 | 0.231 | 0.136 | 0.0424 | 0.353 | 3.09 | 2.47 |
| 8 | 40.1 | 0.630 | 0.233 | 0.137 | 0.0388 | 0.334 | 3.15 | 2.48 |
| 9 | 36.4 | 0.606 | 0.216 | 0.178 | 0.0386 | 0.263 | 2.96 | 2.53 |
| 10 | 38.3 | 0.546 | 0.202 | 0.252 | 0.0382 | 0.222 | 2.91 | 2.61 |
| 11 | 33.5 | 0.592 | 0.222 | 0.186 | 0.0354 | 0.226 | 2.79 | 2.66 |
| 12 | 31.8 | 0.581 | 0.222 | 0.197 | 0.0320 | 0.230 | 2.82 | 2.69 |
| 13 | 32.4 | 0.598 | 0.217 | 0.185 | 0.0277 | 0.274 | 2.89 | 2.78 |
| 14 | 38.8 | 0.616 | 0.204 | 0.180 | 0.0289 | 0.251 | 2.90 | 2.83 |
| 15 | 42.2 | 0.582 | 0.187 | 0.232 | 0.0339 | 0.227 | 2.91 | 2.97 |
| 16 | 84.8 | 0.700 | 0.129 | 0.171 | 0.0387 | 0.177 | 3.07 | 3.13 |
| 17 | 62.3 | 0.697 | 0.110 | 0.193 | 0.0292 | 0.202 | 3.37 | 3.17 |
| 18 | 76.8 | 0.704 | 0.103 | 0.193 | 0.0290 | 0.187 | 3.38 | 3.34 |
| 19 | 104 | 0.709 | 0.0788 | 0.212 | 0.0304 | 0.233 | 3.30 | 3.48 |
| 20 | 99.6 | 0.679 | 0.0652 | 0.256 | 0.0258 | 0.197 | 3.33 | 3.53 |
| 21 | 100 | 0.666 | 0.0477 | 0.287 | 0.0220 | 0.194 | 3.32 | 3.58 |
| 22 | 89.7 | 0.628 | 0.0414 | 0.331 | 0.0163 | 0.279 | 3.35 | 3.53 |
| 23 | 90.0 | 0.653 | 0.0387 | 0.308 | 0.0145 | 0.399 | 3.44 | 3.50 |
| 24 | 98.5 | 0.594 | 0.0297 | 0.377 | 0.0120 | 0.434 | 3.42 | 3.51 |
| 25 | 115 | 0.614 | 0.0314 | 0.354 | 0.0124 | 0.403 | 3.46 | 3.62 |
| 26 | 135 | 0.620 | 0.0274 | 0.353 | 0.0178 | 0.228 | 3.32 | 3.75 |
| 27 | 104 | 0.424 | 0.0123 | 0.564 | 0.0305 | 0.216 | 2.43 | 3.74 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
