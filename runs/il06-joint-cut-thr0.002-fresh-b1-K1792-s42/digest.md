# Digest: il06-joint-cut-thr0.002-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-thr0.002-fresh-b1-K1792-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: thresholds are measured in the layer's cut-off and all start at 1 (rate 0.002), so the mask starts as a magnitude cut-off per layer; in the joint arm each neuron is measured in its own mean magnitude
- config diff from the parent:
  - optim.lr: 0.1 -> 0.002
  - trainable.mask.units: neuron -> layer_cut

## b. Hypothesis and predictions

**Hypothesis**

F (round 1): under the correction the best selection is near magnitude ranking. At 154 a layer this form was 13.0% below the baseline where the old joint arm was 4.0%. At 64 a layer, seed 42, 40,000 fresh contexts: baseline 0.4304, old joint arm 0.3807 (11.6% lower; 12.3% over three seeds). Noise line for one seed: 4.3%.

**Predictions**

- at step 0: share inside own-count top-k 1.00, and a probe KL near the baseline's start, not the joint arm's
- F holds at 64: validation KL at exactly K at least 4.3% below the old joint arm (under 0.364) and more than 15% below the baseline (under 0.366)
- F adds nothing at 64: within 4.3% of the old joint arm (0.364 to 0.397). At 64 the old arm already leads by 12%, so there may be less left to gain than at 154
- the lower rate is at least as good as the higher (round 2: 0.005 was 3% better than 0.02)

## c. Health flags

- reached the count: no (active_count 1674 against K 1792, -6.6%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.71% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.370 against train_kl_window_mean 0.381 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.375 | 0.430 [-12.8%] | - | 0.381 [-1.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.363 | 0.422 [-14.0%] | - | 0.375 [-3.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.366 | 0.422 [-13.5%] | - | 0.379 [-3.5%] |
| active_count, final step (neurons per token; nearer K is better) | 1674 | 1792 | - | 1786 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: selection numbers at 90% of their final movement
- step 900: spike: one training batch at 1.31 nats against a mean of 0.576 before it
- step 950: spike: one training batch at 2.22 nats against a mean of 0.673 before it
- step 1600: spike: one training batch at 1.29 nats against a mean of 0.495 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 4950: best validation_kl on the probe batch: 0.365 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.213 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000102)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.26 | 2.06 | 2440 | 0.388 | 0.000344 | 0.644 | 0.172 | 0.00363 |
| 20 | 1.66 | 1.40 | 2510 | 0.842 | 0.000924 | 0.638 | 0.423 | 0.00835 |
| 40 | 0.819 | 0.863 | 2570 | 1.66 | 0.00258 | 0.633 | 0.863 | 0.0142 |
| 60 | 0.696 | 0.714 | 2480 | 2.48 | 0.00710 | 0.646 | 1.23 | 0.0170 |
| 120 | 0.622 | 0.642 | 2250 | 4.40 | 0.0551 | 0.663 | 2.63 | 0.0229 |
| 220 | 0.633 | 0.630 | 1810 | 5.30 | 0.159 | 0.657 | 4.35 | 0.0303 |
| 420 | 0.596 | 0.620 | 1800 | 5.02 | 0.211 | 0.650 | 6.67 | 0.0377 |
| 800 | 0.516 | 0.558 | 1730 | 3.83 | 0.249 | 0.637 | 9.72 | 0.0461 |
| 1450 | 0.500 | 0.514 | 1700 | 1.57 | 0.300 | 0.625 | 13.6 | 0.0559 |
| 2700 | 0.440 | 0.452 | 1750 | 0.0554 | 0.282 | 0.622 | 16.7 | 0.0642 |
| 5000 | 0.366 | 0.382 | 1670 | 0 | 0.262 | 0.594 | 17.6 | 0.0671 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 44.3 | 0.465 | 0.332 | 0.203 | 0.102 | 0.166 | 2.48 | 1.97 |
| 1 | 42.6 | 0.420 | 0.313 | 0.266 | 0.133 | 0.259 | 2.94 | 2.40 |
| 2 | 38.4 | 0.439 | 0.320 | 0.241 | 0.0849 | 0.310 | 3.21 | 2.65 |
| 3 | 38.1 | 0.524 | 0.265 | 0.210 | 0.0743 | 0.314 | 3.28 | 2.70 |
| 4 | 41.5 | 0.590 | 0.260 | 0.149 | 0.0707 | 0.349 | 3.26 | 2.75 |
| 5 | 46.6 | 0.586 | 0.264 | 0.150 | 0.0658 | 0.331 | 3.26 | 2.69 |
| 6 | 49.7 | 0.641 | 0.253 | 0.106 | 0.0595 | 0.331 | 3.43 | 2.76 |
| 7 | 44.6 | 0.627 | 0.241 | 0.132 | 0.0451 | 0.329 | 3.38 | 2.80 |
| 8 | 44.5 | 0.624 | 0.243 | 0.133 | 0.0398 | 0.312 | 3.45 | 2.80 |
| 9 | 39.2 | 0.603 | 0.226 | 0.172 | 0.0403 | 0.248 | 3.27 | 2.85 |
| 10 | 37.4 | 0.542 | 0.214 | 0.244 | 0.0412 | 0.223 | 3.17 | 2.96 |
| 11 | 33.2 | 0.583 | 0.234 | 0.184 | 0.0371 | 0.230 | 3.23 | 3.00 |
| 12 | 31.0 | 0.577 | 0.232 | 0.192 | 0.0333 | 0.239 | 3.24 | 3.05 |
| 13 | 32.9 | 0.590 | 0.228 | 0.182 | 0.0282 | 0.267 | 3.32 | 3.16 |
| 14 | 37.6 | 0.608 | 0.213 | 0.179 | 0.0299 | 0.257 | 3.35 | 3.23 |
| 15 | 38.7 | 0.574 | 0.196 | 0.230 | 0.0364 | 0.234 | 3.34 | 3.36 |
| 16 | 51.9 | 0.668 | 0.148 | 0.183 | 0.0468 | 0.153 | 3.35 | 3.55 |
| 17 | 52.3 | 0.683 | 0.119 | 0.198 | 0.0329 | 0.213 | 3.67 | 3.63 |
| 18 | 57.5 | 0.686 | 0.114 | 0.201 | 0.0334 | 0.176 | 3.63 | 3.79 |
| 19 | 61.8 | 0.687 | 0.0902 | 0.222 | 0.0409 | 0.139 | 3.50 | 3.93 |
| 20 | 69.9 | 0.664 | 0.0733 | 0.262 | 0.0316 | 0.155 | 3.47 | 3.96 |
| 21 | 74.7 | 0.654 | 0.0535 | 0.293 | 0.0258 | 0.152 | 3.43 | 3.95 |
| 22 | 90.3 | 0.625 | 0.0452 | 0.330 | 0.0164 | 0.287 | 3.48 | 3.85 |
| 23 | 102 | 0.649 | 0.0408 | 0.310 | 0.0132 | 0.372 | 3.57 | 3.77 |
| 24 | 114 | 0.596 | 0.0315 | 0.372 | 0.0117 | 0.408 | 3.56 | 3.77 |
| 25 | 131 | 0.610 | 0.0331 | 0.357 | 0.0119 | 0.409 | 3.60 | 3.85 |
| 26 | 132 | 0.615 | 0.0289 | 0.356 | 0.0196 | 0.280 | 3.43 | 3.95 |
| 27 | 96.4 | 0.430 | 0.0128 | 0.557 | 0.0325 | 0.194 | 2.54 | 3.86 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
