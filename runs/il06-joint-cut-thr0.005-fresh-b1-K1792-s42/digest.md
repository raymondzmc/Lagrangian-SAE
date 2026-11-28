# Digest: il06-joint-cut-thr0.005-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: thresholds are measured in the layer's cut-off and all start at 1 (rate 0.005), so the mask starts as a magnitude cut-off per layer; in the joint arm each neuron is measured in its own mean magnitude
- config diff from the parent:
  - optim.lr: 0.1 -> 0.005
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

- reached the count: yes (active_count 1776 against K 1792, -0.9%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.43% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.350 against train_kl_window_mean 0.359 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.358 | 0.430 [-16.8%] | - | 0.381 [-5.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.341 | 0.422 [-19.2%] | - | 0.375 [-8.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.345 | 0.422 [-18.3%] | - | 0.379 [-8.9%] |
| active_count, final step (neurons per token; nearer K is better) | 1776 | 1792 | - | 1786 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 550: spike: one training batch at 1.40 nats against a mean of 0.601 before it
- step 850: selection numbers at 90% of their final movement
- step 900: spike: one training batch at 1.54 nats against a mean of 0.585 before it
- step 1600: spike: one training batch at 1.05 nats against a mean of 0.492 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.343 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0134) from here on
- step 5000: kept set never stops changing (final rate 0.215 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.27 | 2.06 | 2440 | 0.395 | 0.000865 | 0.642 | 0.172 | 0.00363 |
| 20 | 1.59 | 1.39 | 2520 | 0.843 | 0.00231 | 0.637 | 0.422 | 0.00834 |
| 40 | 0.817 | 0.870 | 2550 | 1.67 | 0.00644 | 0.637 | 0.860 | 0.0142 |
| 60 | 0.698 | 0.719 | 2410 | 2.40 | 0.0175 | 0.656 | 1.23 | 0.0171 |
| 120 | 0.660 | 0.681 | 1910 | 3.44 | 0.116 | 0.670 | 2.65 | 0.0238 |
| 220 | 0.636 | 0.636 | 1730 | 3.15 | 0.173 | 0.651 | 4.38 | 0.0309 |
| 420 | 0.620 | 0.614 | 1810 | 2.76 | 0.210 | 0.654 | 6.96 | 0.0381 |
| 800 | 0.545 | 0.585 | 1760 | 1.61 | 0.261 | 0.627 | 9.94 | 0.0466 |
| 1450 | 0.487 | 0.507 | 1770 | 0.306 | 0.299 | 0.607 | 13.2 | 0.0541 |
| 2700 | 0.413 | 0.431 | 1770 | 0.100 | 0.316 | 0.581 | 16.1 | 0.0616 |
| 5000 | 0.345 | 0.360 | 1780 | 0.0134 | 0.302 | 0.545 | 17.0 | 0.0644 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 51.2 | 0.499 | 0.285 | 0.216 | 0.0787 | 0.161 | 1.94 | 1.57 |
| 1 | 38.3 | 0.423 | 0.298 | 0.279 | 0.0719 | 0.299 | 2.78 | 2.26 |
| 2 | 36.0 | 0.439 | 0.312 | 0.249 | 0.0803 | 0.348 | 3.14 | 2.56 |
| 3 | 33.9 | 0.523 | 0.261 | 0.216 | 0.0716 | 0.363 | 3.16 | 2.62 |
| 4 | 36.7 | 0.591 | 0.256 | 0.153 | 0.0696 | 0.412 | 3.19 | 2.65 |
| 5 | 42.0 | 0.586 | 0.260 | 0.154 | 0.0646 | 0.383 | 3.18 | 2.60 |
| 6 | 44.8 | 0.641 | 0.250 | 0.109 | 0.0596 | 0.386 | 3.34 | 2.67 |
| 7 | 39.7 | 0.628 | 0.238 | 0.135 | 0.0461 | 0.392 | 3.28 | 2.70 |
| 8 | 39.4 | 0.625 | 0.239 | 0.136 | 0.0403 | 0.372 | 3.33 | 2.70 |
| 9 | 35.8 | 0.602 | 0.223 | 0.176 | 0.0401 | 0.290 | 3.16 | 2.74 |
| 10 | 37.0 | 0.540 | 0.210 | 0.250 | 0.0397 | 0.248 | 3.08 | 2.85 |
| 11 | 31.8 | 0.583 | 0.230 | 0.187 | 0.0363 | 0.256 | 3.17 | 2.90 |
| 12 | 30.9 | 0.577 | 0.228 | 0.195 | 0.0326 | 0.261 | 3.19 | 2.93 |
| 13 | 31.2 | 0.591 | 0.225 | 0.185 | 0.0281 | 0.307 | 3.23 | 3.03 |
| 14 | 37.9 | 0.609 | 0.210 | 0.181 | 0.0296 | 0.278 | 3.26 | 3.09 |
| 15 | 40.5 | 0.575 | 0.192 | 0.233 | 0.0352 | 0.255 | 3.24 | 3.21 |
| 16 | 81.1 | 0.692 | 0.134 | 0.173 | 0.0396 | 0.181 | 3.23 | 3.37 |
| 17 | 61.3 | 0.693 | 0.114 | 0.193 | 0.0307 | 0.225 | 3.50 | 3.44 |
| 18 | 75.1 | 0.698 | 0.108 | 0.194 | 0.0306 | 0.199 | 3.50 | 3.60 |
| 19 | 103 | 0.706 | 0.0824 | 0.212 | 0.0326 | 0.228 | 3.40 | 3.73 |
| 20 | 98.3 | 0.679 | 0.0679 | 0.253 | 0.0265 | 0.199 | 3.37 | 3.76 |
| 21 | 100 | 0.666 | 0.0497 | 0.284 | 0.0220 | 0.197 | 3.32 | 3.78 |
| 22 | 90.8 | 0.630 | 0.0438 | 0.327 | 0.0163 | 0.305 | 3.37 | 3.69 |
| 23 | 92.7 | 0.652 | 0.0402 | 0.307 | 0.0137 | 0.437 | 3.49 | 3.64 |
| 24 | 102 | 0.599 | 0.0311 | 0.370 | 0.0121 | 0.493 | 3.48 | 3.65 |
| 25 | 120 | 0.614 | 0.0321 | 0.354 | 0.0122 | 0.480 | 3.52 | 3.74 |
| 26 | 139 | 0.620 | 0.0282 | 0.352 | 0.0186 | 0.275 | 3.36 | 3.85 |
| 27 | 105 | 0.424 | 0.0128 | 0.563 | 0.0329 | 0.225 | 2.48 | 3.77 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
