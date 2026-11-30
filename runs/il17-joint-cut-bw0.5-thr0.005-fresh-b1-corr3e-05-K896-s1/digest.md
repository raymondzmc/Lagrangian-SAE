# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s1

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s1
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the frozen form, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: no (active_count 853.4 against K 896.0, -4.8%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.71% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.619 against train_kl_window_mean 0.641 over the last 10% of steps (-3.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.638 | 0.742 [-14.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.607 | 0.704 [-13.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.616 | 0.704 [-12.4%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 853.4 | 896.0 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 370: selection numbers at 90% of their final movement
- step 2100: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2900: bypass matrix at 90% of its final norm
- step 3450: correction_update_to_weight_ratio under 1e-4 from here on
- step 4700: best validation_kl on the probe batch: 0.610 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0769) from here on
- step 5000: kept set never stops changing (final rate 0.298 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 8.14 | - | 829 | - | 0 | 0.589 | 0 | 0 |
| 10 | 7.41 | 6.92 | 823 | 0.0491 | 0.000605 | 0.599 | 0.0749 | 0.000517 |
| 20 | 5.49 | 5.55 | 717 | 0.289 | 0.00178 | 0.630 | 0.217 | 0.00164 |
| 40 | 4.32 | 4.49 | 1040 | 0.994 | 0.00479 | 0.645 | 0.415 | 0.00264 |
| 60 | 3.14 | 3.48 | 1360 | 2.30 | 0.0106 | 0.568 | 0.601 | 0.00379 |
| 120 | 1.26 | 1.32 | 1250 | 6.24 | 0.0964 | 0.595 | 1.24 | 0.00673 |
| 220 | 1.21 | 1.29 | 860 | 7.86 | 0.288 | 0.610 | 1.95 | 0.00957 |
| 420 | 1.05 | 1.03 | 772 | 6.43 | 0.341 | 0.583 | 2.95 | 0.0119 |
| 800 | 0.878 | 0.922 | 800 | 3.16 | 0.359 | 0.580 | 4.33 | 0.0137 |
| 1450 | 0.771 | 0.787 | 846 | 0.183 | 0.356 | 0.569 | 6.06 | 0.0148 |
| 2700 | 0.664 | 0.695 | 862 | 0.0134 | 0.373 | 0.547 | 8.05 | 0.0164 |
| 5000 | 0.616 | 0.646 | 853 | 0.0769 | 0.373 | 0.521 | 8.91 | 0.0173 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 22.0 | 0.591 | 0.137 | 0.271 | 0.0934 | 0.163 | 0.400 | 0.438 |
| 1 | 22.3 | 0.420 | 0.152 | 0.427 | 0.0600 | 0.224 | 0.758 | 0.815 |
| 2 | 23.7 | 0.577 | 0.162 | 0.261 | 0.0653 | 0.364 | 1.18 | 1.04 |
| 3 | 21.0 | 0.508 | 0.126 | 0.366 | 0.0631 | 0.387 | 1.17 | 1.10 |
| 4 | 25.6 | 0.650 | 0.134 | 0.216 | 0.0689 | 0.449 | 1.47 | 1.06 |
| 5 | 26.5 | 0.700 | 0.127 | 0.173 | 0.0738 | 0.427 | 1.39 | 1.06 |
| 6 | 30.8 | 0.735 | 0.118 | 0.147 | 0.0690 | 0.476 | 1.47 | 1.09 |
| 7 | 25.0 | 0.721 | 0.116 | 0.163 | 0.0512 | 0.478 | 1.30 | 1.12 |
| 8 | 26.0 | 0.731 | 0.111 | 0.158 | 0.0519 | 0.446 | 1.42 | 1.15 |
| 9 | 21.0 | 0.669 | 0.0999 | 0.231 | 0.0502 | 0.359 | 1.33 | 1.20 |
| 10 | 21.0 | 0.542 | 0.0848 | 0.374 | 0.0553 | 0.316 | 1.32 | 1.28 |
| 11 | 16.2 | 0.640 | 0.103 | 0.257 | 0.0476 | 0.328 | 1.27 | 1.30 |
| 12 | 13.6 | 0.649 | 0.116 | 0.235 | 0.0383 | 0.336 | 1.23 | 1.33 |
| 13 | 14.0 | 0.651 | 0.113 | 0.236 | 0.0334 | 0.352 | 1.27 | 1.38 |
| 14 | 15.9 | 0.682 | 0.101 | 0.217 | 0.0323 | 0.352 | 1.32 | 1.41 |
| 15 | 16.2 | 0.625 | 0.0990 | 0.276 | 0.0325 | 0.321 | 1.39 | 1.63 |
| 16 | 45.5 | 0.765 | 0.0502 | 0.185 | 0.0584 | 0.221 | 1.90 | 1.71 |
| 17 | 28.5 | 0.687 | 0.0381 | 0.275 | 0.0304 | 0.286 | 2.00 | 1.71 |
| 18 | 32.7 | 0.691 | 0.0337 | 0.275 | 0.0291 | 0.278 | 1.93 | 1.82 |
| 19 | 40.3 | 0.703 | 0.0240 | 0.273 | 0.0313 | 0.245 | 2.03 | 1.93 |
| 20 | 40.1 | 0.638 | 0.0200 | 0.342 | 0.0221 | 0.264 | 2.35 | 2.37 |
| 21 | 39.5 | 0.639 | 0.0159 | 0.345 | 0.0201 | 0.309 | 2.40 | 2.43 |
| 22 | 39.1 | 0.595 | 0.0132 | 0.392 | 0.0159 | 0.436 | 2.41 | 2.55 |
| 23 | 42.0 | 0.607 | 0.0121 | 0.381 | 0.0130 | 0.597 | 2.52 | 2.49 |
| 24 | 47.0 | 0.509 | 0.00840 | 0.483 | 0.0134 | 0.662 | 2.26 | 2.48 |
| 25 | 54.5 | 0.513 | 0.00679 | 0.480 | 0.0167 | 0.607 | 2.21 | 2.53 |
| 26 | 56.3 | 0.386 | 0.00451 | 0.609 | 0.0219 | 0.402 | 1.94 | 2.52 |
| 27 | 46.8 | 0.281 | 0.00158 | 0.717 | 0.0338 | 0.369 | 1.20 | 2.36 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
