# Digest: il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42

## a. Header

- run: il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42
- parent: none
- git commit: d74c8a9ead
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il17-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42**

Parent: `il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K1792-s42` (the method). One change: `mask.track_cut: 0.05`.
Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** As on Qwen3-0.6B, with a larger drift to absorb (the parent's count reaches 1.78 K at step 50
with the thresholds still at 1.00, and its thresholds end at 1.37).

**Predictions.**
1. Count over K peaks under 1.4 in the first 1,000 steps (parent: 1.73 over a 50-step window).
2. The multiplier peaks under 5 (parent: 8.6).
3. The mean threshold ends between 0.9 and 1.2 (parent: 1.37).
4. Validation KL at K is not more than 4.7% above the parent's 0.4727.
5. The count over the last 500 steps is within 2% of K and the scoring scale within 0.98 to 1.02.

## c. Health flags

- reached the count: no (active_count 1763 against K 1792, -1.6%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.92% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.443 against train_kl_window_mean 0.468 over the last 10% of steps (-5.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.466 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.431 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.437 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1763 | - | - | - |
| trained numbers (count) | 235110400 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2000: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2650: selection numbers at 90% of their final movement
- step 2700: bypass matrix at 90% of its final norm
- step 3600: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.430 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.213) from here on
- step 5000: kept set never stops changing (final rate 0.307 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.710 | 0 | 0 |
| 10 | 4.10 | 4.73 | 1700 | 0.0208 | 0.000732 | 0.713 | 0.0815 | 0.000546 |
| 20 | 3.26 | 3.49 | 1940 | 0.446 | 0.00213 | 0.690 | 0.220 | 0.00146 |
| 40 | 2.12 | 2.25 | 1810 | 0.573 | 0.00620 | 0.699 | 0.549 | 0.00345 |
| 60 | 1.34 | 1.62 | 1710 | 0.694 | 0.0109 | 0.698 | 0.817 | 0.00503 |
| 120 | 0.927 | 0.967 | 1680 | 0.731 | 0.0251 | 0.702 | 1.44 | 0.00681 |
| 220 | 0.761 | 0.864 | 1720 | 0.550 | 0.0413 | 0.697 | 2.17 | 0.00781 |
| 420 | 0.676 | 0.770 | 1710 | 0.379 | 0.0627 | 0.683 | 3.25 | 0.00906 |
| 800 | 0.616 | 0.642 | 1700 | 0.303 | 0.0928 | 0.654 | 4.76 | 0.0104 |
| 1450 | 0.561 | 0.605 | 1710 | 0.227 | 0.129 | 0.618 | 6.69 | 0.0118 |
| 2700 | 0.477 | 0.507 | 1750 | 0.247 | 0.167 | 0.581 | 8.78 | 0.0130 |
| 5000 | 0.437 | 0.465 | 1760 | 0.213 | 0.184 | 0.563 | 9.55 | 0.0138 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 51.3 | 0.617 | 0.122 | 0.261 | 0.0673 | 0.115 | 0.521 | 0.486 |
| 1 | 42.0 | 0.446 | 0.139 | 0.414 | 0.0454 | 0.151 | 0.960 | 0.931 |
| 2 | 41.6 | 0.584 | 0.155 | 0.262 | 0.0554 | 0.174 | 1.45 | 1.23 |
| 3 | 39.5 | 0.514 | 0.117 | 0.370 | 0.0587 | 0.194 | 1.51 | 1.33 |
| 4 | 41.1 | 0.651 | 0.125 | 0.224 | 0.0603 | 0.186 | 1.67 | 1.28 |
| 5 | 50.4 | 0.709 | 0.119 | 0.172 | 0.0623 | 0.138 | 1.56 | 1.27 |
| 6 | 50.2 | 0.739 | 0.114 | 0.147 | 0.0577 | 0.135 | 1.63 | 1.30 |
| 7 | 41.8 | 0.722 | 0.114 | 0.165 | 0.0488 | 0.183 | 1.61 | 1.33 |
| 8 | 44.2 | 0.743 | 0.104 | 0.153 | 0.0446 | 0.167 | 1.68 | 1.34 |
| 9 | 43.4 | 0.692 | 0.0906 | 0.218 | 0.0429 | 0.146 | 1.56 | 1.39 |
| 10 | 49.4 | 0.584 | 0.0724 | 0.343 | 0.0427 | 0.131 | 1.57 | 1.43 |
| 11 | 44.1 | 0.698 | 0.0859 | 0.217 | 0.0396 | 0.136 | 1.54 | 1.46 |
| 12 | 41.2 | 0.716 | 0.0905 | 0.193 | 0.0331 | 0.137 | 1.55 | 1.46 |
| 13 | 41.7 | 0.720 | 0.0863 | 0.194 | 0.0287 | 0.147 | 1.58 | 1.50 |
| 14 | 48.2 | 0.748 | 0.0779 | 0.174 | 0.0260 | 0.142 | 1.66 | 1.53 |
| 15 | 52.9 | 0.700 | 0.0761 | 0.224 | 0.0263 | 0.145 | 1.68 | 1.72 |
| 16 | 103 | 0.801 | 0.0420 | 0.157 | 0.0398 | 0.236 | 2.01 | 1.87 |
| 17 | 72.0 | 0.732 | 0.0315 | 0.237 | 0.0217 | 0.176 | 2.08 | 1.83 |
| 18 | 81.1 | 0.741 | 0.0270 | 0.232 | 0.0202 | 0.207 | 2.03 | 1.89 |
| 19 | 98.4 | 0.755 | 0.0182 | 0.227 | 0.0210 | 0.264 | 2.10 | 1.93 |
| 20 | 90.9 | 0.690 | 0.0144 | 0.296 | 0.0161 | 0.227 | 2.26 | 2.20 |
| 21 | 87.1 | 0.690 | 0.0110 | 0.299 | 0.0132 | 0.219 | 2.29 | 2.23 |
| 22 | 73.9 | 0.645 | 0.00924 | 0.346 | 0.0107 | 0.189 | 2.32 | 2.32 |
| 23 | 67.7 | 0.648 | 0.00853 | 0.343 | 0.00972 | 0.179 | 2.37 | 2.30 |
| 24 | 73.6 | 0.562 | 0.00614 | 0.431 | 0.0104 | 0.186 | 2.23 | 2.30 |
| 25 | 89.7 | 0.569 | 0.00514 | 0.426 | 0.0129 | 0.228 | 2.25 | 2.35 |
| 26 | 107 | 0.453 | 0.00371 | 0.544 | 0.0163 | 0.288 | 2.09 | 2.37 |
| 27 | 95.1 | 0.360 | 0.00130 | 0.638 | 0.0182 | 0.318 | 1.34 | 2.21 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
