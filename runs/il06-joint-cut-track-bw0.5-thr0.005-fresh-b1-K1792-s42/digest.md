# Digest: il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42
- parent: none
- git commit: d74c8a9ead
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il06-joint-cut-track-bw0.5-thr0.005-fresh-b1-K1792-s42**

Parent: `il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42` (the method). One change: `mask.track_cut: 0.05`.
Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** The early rise of the count is the activations growing under the correction, in units fixed at
calibration. A cut-off that follows the batch absorbs it, so the thresholds no longer have to.

**Predictions.**
1. Count over K peaks under 1.25 in the first 1,000 steps (parent: 1.32 over a 50-step window).
2. The multiplier peaks under 3.2 (the parent's peak).
3. The mean threshold ends between 0.9 and 1.15 (parent: 1.26).
4. Validation KL at K is not more than 1.4% above the parent's 0.3605 (no cost where the method works). Lower is
   possible but not predicted.
5. The count over the last 500 steps is within 2% of K and the scoring scale within 0.98 to 1.02.

## c. Health flags

- reached the count: yes (active_count 1786 against K 1792, -0.4%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.358 against train_kl_window_mean 0.362 over the last 10% of steps (-1.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.365 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.352 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.356 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1786 | - | - | - |
| trained numbers (count) | 58834944 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.68 nats against a mean of 0.577 before it
- step 1200: spike: one training batch at 1.19 nats against a mean of 0.518 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 2650: selection numbers at 90% of their final movement
- step 3050: spike: one training batch at 0.985 nats against a mean of 0.411 before it
- step 4900: best validation_kl on the probe batch: 0.353 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.157) from here on
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000102)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.28 | 2.10 | 2330 | 0.328 | 0.000958 | 0.660 | 0.172 | 0.00367 |
| 20 | 1.66 | 1.49 | 2110 | 0.453 | 0.00253 | 0.700 | 0.425 | 0.00871 |
| 40 | 0.933 | 0.978 | 1900 | 0.524 | 0.00616 | 0.736 | 0.881 | 0.0155 |
| 60 | 0.798 | 0.827 | 1780 | 0.534 | 0.0105 | 0.737 | 1.26 | 0.0187 |
| 120 | 0.689 | 0.703 | 1780 | 0.492 | 0.0253 | 0.733 | 2.64 | 0.0246 |
| 220 | 0.623 | 0.630 | 1780 | 0.397 | 0.0456 | 0.726 | 4.33 | 0.0302 |
| 420 | 0.600 | 0.605 | 1760 | 0.309 | 0.0791 | 0.707 | 7.12 | 0.0407 |
| 800 | 0.516 | 0.577 | 1770 | 0.246 | 0.122 | 0.663 | 9.79 | 0.0465 |
| 1450 | 0.473 | 0.496 | 1780 | 0.182 | 0.170 | 0.616 | 13.0 | 0.0535 |
| 2700 | 0.414 | 0.428 | 1780 | 0.212 | 0.217 | 0.580 | 16.0 | 0.0606 |
| 5000 | 0.356 | 0.364 | 1790 | 0.157 | 0.239 | 0.558 | 17.1 | 0.0642 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 55.5 | 0.485 | 0.308 | 0.207 | 0.0848 | 0.116 | 2.12 | 1.72 |
| 1 | 37.8 | 0.423 | 0.303 | 0.274 | 0.113 | 0.216 | 2.82 | 2.30 |
| 2 | 38.3 | 0.441 | 0.314 | 0.245 | 0.0800 | 0.229 | 3.16 | 2.58 |
| 3 | 36.1 | 0.525 | 0.260 | 0.215 | 0.0708 | 0.251 | 3.19 | 2.63 |
| 4 | 36.8 | 0.593 | 0.253 | 0.154 | 0.0689 | 0.258 | 3.17 | 2.67 |
| 5 | 42.1 | 0.587 | 0.258 | 0.155 | 0.0662 | 0.198 | 3.16 | 2.62 |
| 6 | 43.1 | 0.641 | 0.250 | 0.110 | 0.0593 | 0.193 | 3.32 | 2.68 |
| 7 | 38.2 | 0.625 | 0.238 | 0.137 | 0.0456 | 0.257 | 3.26 | 2.72 |
| 8 | 38.1 | 0.623 | 0.239 | 0.138 | 0.0431 | 0.245 | 3.32 | 2.71 |
| 9 | 38.6 | 0.605 | 0.219 | 0.176 | 0.0398 | 0.188 | 3.13 | 2.74 |
| 10 | 43.7 | 0.550 | 0.203 | 0.247 | 0.0391 | 0.161 | 3.07 | 2.84 |
| 11 | 41.2 | 0.600 | 0.219 | 0.180 | 0.0358 | 0.162 | 3.15 | 2.88 |
| 12 | 40.8 | 0.595 | 0.216 | 0.189 | 0.0317 | 0.166 | 3.15 | 2.91 |
| 13 | 39.0 | 0.606 | 0.214 | 0.180 | 0.0277 | 0.184 | 3.18 | 3.00 |
| 14 | 46.2 | 0.624 | 0.199 | 0.176 | 0.0300 | 0.165 | 3.21 | 3.04 |
| 15 | 51.0 | 0.591 | 0.185 | 0.224 | 0.0348 | 0.166 | 3.20 | 3.16 |
| 16 | 98.4 | 0.706 | 0.127 | 0.167 | 0.0367 | 0.240 | 3.23 | 3.29 |
| 17 | 71.2 | 0.702 | 0.109 | 0.189 | 0.0292 | 0.188 | 3.43 | 3.35 |
| 18 | 88.2 | 0.708 | 0.102 | 0.190 | 0.0287 | 0.239 | 3.40 | 3.48 |
| 19 | 113 | 0.713 | 0.0794 | 0.207 | 0.0308 | 0.327 | 3.41 | 3.63 |
| 20 | 105 | 0.683 | 0.0656 | 0.252 | 0.0248 | 0.315 | 3.40 | 3.67 |
| 21 | 103 | 0.666 | 0.0479 | 0.286 | 0.0221 | 0.328 | 3.37 | 3.73 |
| 22 | 81.1 | 0.626 | 0.0434 | 0.331 | 0.0174 | 0.262 | 3.43 | 3.70 |
| 23 | 72.2 | 0.645 | 0.0412 | 0.314 | 0.0162 | 0.242 | 3.54 | 3.70 |
| 24 | 76.8 | 0.590 | 0.0326 | 0.377 | 0.0145 | 0.259 | 3.55 | 3.74 |
| 25 | 94.1 | 0.608 | 0.0340 | 0.358 | 0.0146 | 0.337 | 3.60 | 3.84 |
| 26 | 126 | 0.619 | 0.0292 | 0.352 | 0.0206 | 0.430 | 3.46 | 3.95 |
| 27 | 90.9 | 0.431 | 0.0128 | 0.556 | 0.0340 | 0.373 | 2.53 | 3.86 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
