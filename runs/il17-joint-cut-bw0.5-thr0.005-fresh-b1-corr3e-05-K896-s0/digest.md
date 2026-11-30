# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s0

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s0
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the frozen form, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: no (active_count 868.3 against K 896.0, -3.1%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.94% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.616 against train_kl_window_mean 0.632 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.635 | 0.717 [-11.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.606 | 0.663 [-8.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.614 | 0.663 [-7.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 868.3 | 896.0 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 550: selection numbers at 90% of their final movement
- step 1700: output_share_from_bypass at 90% of its final value
- step 2100: spike: one training batch at 1.60 nats against a mean of 0.744 before it
- step 2650: re-mixing matrix at 90% of its final change
- step 2850: bypass matrix at 90% of its final norm
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 3700: spike: one training batch at 1.49 nats against a mean of 0.666 before it
- step 4350: spike: one training batch at 1.46 nats against a mean of 0.637 before it
- step 4850: best validation_kl on the probe batch: 0.602 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.115) from here on
- step 5000: kept set never stops changing (final rate 0.293 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 8.26 | - | 804 | - | 0 | 0.582 | 0 | 0 |
| 10 | 5.86 | 7.33 | 647 | 0.206 | 0.000615 | 0.606 | 0.0971 | 0.000800 |
| 20 | 5.58 | 5.45 | 634 | 0.0702 | 0.00173 | 0.605 | 0.257 | 0.00194 |
| 40 | 4.37 | 4.61 | 948 | 0.416 | 0.00422 | 0.658 | 0.463 | 0.00300 |
| 60 | 3.25 | 3.50 | 1300 | 2.23 | 0.00937 | 0.575 | 0.652 | 0.00401 |
| 120 | 1.25 | 1.46 | 1240 | 5.90 | 0.0897 | 0.594 | 1.35 | 0.00687 |
| 220 | 1.18 | 1.33 | 846 | 7.25 | 0.271 | 0.610 | 2.14 | 0.00979 |
| 420 | 0.999 | 1.07 | 790 | 5.65 | 0.310 | 0.586 | 3.17 | 0.0120 |
| 800 | 0.893 | 0.944 | 776 | 2.47 | 0.332 | 0.575 | 4.62 | 0.0137 |
| 1450 | 0.754 | 0.801 | 840 | 0.222 | 0.329 | 0.564 | 6.47 | 0.0152 |
| 2700 | 0.681 | 0.675 | 834 | 0.225 | 0.357 | 0.543 | 8.48 | 0.0166 |
| 5000 | 0.614 | 0.636 | 868 | 0.115 | 0.357 | 0.520 | 9.36 | 0.0173 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 22.2 | 0.590 | 0.140 | 0.270 | 0.0978 | 0.159 | 0.452 | 0.422 |
| 1 | 21.6 | 0.414 | 0.159 | 0.427 | 0.0591 | 0.228 | 0.866 | 0.897 |
| 2 | 22.7 | 0.571 | 0.158 | 0.271 | 0.0647 | 0.373 | 1.19 | 1.05 |
| 3 | 20.8 | 0.510 | 0.124 | 0.366 | 0.0625 | 0.383 | 1.33 | 1.14 |
| 4 | 24.9 | 0.653 | 0.132 | 0.215 | 0.0720 | 0.435 | 1.57 | 1.12 |
| 5 | 26.7 | 0.702 | 0.124 | 0.175 | 0.0720 | 0.410 | 1.40 | 1.10 |
| 6 | 31.7 | 0.739 | 0.116 | 0.146 | 0.0675 | 0.454 | 1.60 | 1.15 |
| 7 | 25.7 | 0.721 | 0.115 | 0.164 | 0.0521 | 0.455 | 1.58 | 1.19 |
| 8 | 26.4 | 0.735 | 0.108 | 0.156 | 0.0509 | 0.445 | 1.55 | 1.22 |
| 9 | 21.5 | 0.672 | 0.0987 | 0.229 | 0.0506 | 0.341 | 1.56 | 1.31 |
| 10 | 21.3 | 0.547 | 0.0827 | 0.370 | 0.0540 | 0.304 | 1.50 | 1.38 |
| 11 | 16.9 | 0.644 | 0.103 | 0.253 | 0.0480 | 0.308 | 1.40 | 1.43 |
| 12 | 14.5 | 0.653 | 0.117 | 0.230 | 0.0383 | 0.318 | 1.38 | 1.47 |
| 13 | 14.8 | 0.655 | 0.113 | 0.232 | 0.0340 | 0.333 | 1.37 | 1.52 |
| 14 | 16.0 | 0.680 | 0.105 | 0.215 | 0.0323 | 0.343 | 1.47 | 1.58 |
| 15 | 16.8 | 0.628 | 0.0976 | 0.275 | 0.0319 | 0.305 | 1.51 | 1.76 |
| 16 | 46.4 | 0.766 | 0.0514 | 0.183 | 0.0560 | 0.212 | 2.00 | 1.84 |
| 17 | 28.9 | 0.688 | 0.0385 | 0.274 | 0.0309 | 0.266 | 2.05 | 1.82 |
| 18 | 33.9 | 0.694 | 0.0335 | 0.273 | 0.0293 | 0.259 | 2.01 | 1.92 |
| 19 | 41.9 | 0.708 | 0.0238 | 0.268 | 0.0325 | 0.239 | 2.09 | 1.99 |
| 20 | 41.7 | 0.643 | 0.0197 | 0.337 | 0.0220 | 0.250 | 2.36 | 2.40 |
| 21 | 41.6 | 0.647 | 0.0159 | 0.338 | 0.0202 | 0.282 | 2.41 | 2.48 |
| 22 | 40.3 | 0.600 | 0.0134 | 0.387 | 0.0158 | 0.392 | 2.44 | 2.62 |
| 23 | 42.4 | 0.607 | 0.0123 | 0.380 | 0.0124 | 0.550 | 2.56 | 2.57 |
| 24 | 48.1 | 0.514 | 0.00830 | 0.478 | 0.0126 | 0.616 | 2.31 | 2.54 |
| 25 | 54.7 | 0.515 | 0.00671 | 0.478 | 0.0172 | 0.564 | 2.30 | 2.58 |
| 26 | 57.9 | 0.389 | 0.00460 | 0.606 | 0.0234 | 0.362 | 2.04 | 2.58 |
| 27 | 46.0 | 0.293 | 0.00159 | 0.706 | 0.0348 | 0.402 | 1.20 | 2.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
