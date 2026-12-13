# Digest: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42

## a. Header

- run: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42
- parent: none
- git commit: unknown
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42**

Parent: `il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42` (the method on the cluster, 64 a layer, seed 42).
One change: `mask.track_cut: 0.05`. Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** On Qwen3-8B the count rises to 2.76 K with the thresholds still at 1 because the correction's
first updates enlarge the activations; the multiplier (peak 31.8) then drives the thresholds past what the budget
needs and the run ends under K. With the cut-off following the batch the units keep their meaning and the control
behaves as on the smaller models.

**Predictions.**
1. Count within 10% of K by step 200 (mean over steps 150 to 200); never above 2 K after step 20.
2. The multiplier's peak in the first 1,000 steps is under 10 (parent: 31.8).
3. The mean threshold ends between 0.8 and 1.3 (parent: about 2.4 to 2.6).
4. Count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02 (parent: about 0.89).
5. Test KL at K below the parent's 0.7088 and below top-k's 0.7162 (same seed).
6. Not predicted either way (it separates H1-with-gain from H3): whether the test KL is more than 2% below the
   tracked cut-off's 0.6815.
(cut here; the rest is in hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2285 against K 2304, -0.8%)
- NaN or spike: yes (0 non-finite values, 19 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.36% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.581 against train_kl_window_mean 0.645 over the last 10% of steps (-10.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | - | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.576 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.579 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2285 | - | - | - |
| trained numbers (count) | - | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: not scored.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 700: output_share_from_bypass at 90% of its final value
- step 1050: spike: one training batch at 2.98 nats against a mean of 0.934 before it
- step 1550: spike: one training batch at 2.93 nats against a mean of 0.851 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2300: selection numbers at 90% of their final movement
- step 2550: spike: one training batch at 2.30 nats against a mean of 0.758 before it
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.576 nats
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.189) from here on
- step 5000: kept set never stops changing (final rate 0.333 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.04 | - | 2030 | - | 0 | 0.504 | 0 | 0 |
| 10 | 5.44 | 5.38 | 3510 | 0.795 | 0.000595 | 0.554 | 0.178 | 0.00394 |
| 20 | 3.09 | 4.17 | 2910 | 1.34 | 0.00211 | 0.608 | 0.505 | 0.00932 |
| 40 | 1.14 | 1.46 | 2500 | 1.59 | 0.00726 | 0.694 | 1.18 | 0.0149 |
| 60 | 1.08 | 1.25 | 2290 | 1.49 | 0.0134 | 0.702 | 1.82 | 0.0191 |
| 120 | 0.974 | 1.07 | 2130 | 1.24 | 0.0296 | 0.691 | 4.18 | 0.0286 |
| 220 | 1.03 | 1.26 | 2210 | 0.864 | 0.0467 | 0.700 | 7.18 | 0.0374 |
| 420 | 0.896 | 0.967 | 2250 | 0.124 | 0.0687 | 0.672 | 10.4 | 0.0384 |
| 800 | 1.07 | 1.25 | 2220 | 0.328 | 0.107 | 0.637 | 15.6 | 0.0509 |
| 1450 | 0.757 | 0.862 | 2290 | 0.228 | 0.139 | 0.605 | 19.9 | 0.0487 |
| 2700 | 0.724 | 0.777 | 2240 | 0.178 | 0.169 | 0.566 | 24.3 | 0.0529 |
| 5000 | 0.579 | 0.637 | 2280 | 0.189 | 0.180 | 0.551 | 25.5 | 0.0522 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 60.0 | 0.336 | 0.387 | 0.277 | 0.0961 | 0.128 | 3.71 | 3.71 |
| 1 | 37.1 | 0.329 | 0.443 | 0.228 | 0.0265 | 0.109 | 3.74 | 2.77 |
| 2 | 38.9 | 0.438 | 0.388 | 0.174 | 0.0228 | 0.224 | 3.56 | 2.78 |
| 3 | 41.1 | 0.521 | 0.314 | 0.165 | 0.0262 | 0.350 | 3.91 | 2.92 |
| 4 | 45.9 | 0.428 | 0.246 | 0.326 | 0.0313 | 0.208 | 4.05 | 3.14 |
| 5 | 62.8 | 0.512 | 0.205 | 0.283 | 0.0308 | 0.152 | 4.17 | 3.25 |
| 6 | 55.0 | 0.550 | 0.196 | 0.254 | 0.0496 | 0.159 | 4.00 | 3.31 |
| 7 | 49.8 | 0.617 | 0.227 | 0.156 | 0.0272 | 0.178 | 4.06 | 3.39 |
| 8 | 49.9 | 0.659 | 0.207 | 0.134 | 0.0383 | 0.168 | 4.03 | 3.41 |
| 9 | 48.0 | 0.640 | 0.208 | 0.151 | 0.0352 | 0.177 | 3.95 | 3.41 |
| 10 | 47.0 | 0.629 | 0.205 | 0.166 | 0.0368 | 0.183 | 4.17 | 3.42 |
| 11 | 45.0 | 0.610 | 0.215 | 0.176 | 0.0382 | 0.187 | 4.13 | 3.44 |
| 12 | 45.8 | 0.612 | 0.201 | 0.187 | 0.0388 | 0.180 | 4.15 | 3.45 |
| 13 | 46.4 | 0.622 | 0.219 | 0.159 | 0.0342 | 0.173 | 4.13 | 3.44 |
| 14 | 42.2 | 0.615 | 0.227 | 0.158 | 0.0351 | 0.185 | 4.17 | 3.45 |
| 15 | 41.9 | 0.635 | 0.235 | 0.130 | 0.0345 | 0.189 | 4.15 | 3.45 |
| 16 | 41.2 | 0.582 | 0.210 | 0.208 | 0.0287 | 0.196 | 4.12 | 3.47 |
| 17 | 42.2 | 0.610 | 0.235 | 0.156 | 0.0296 | 0.181 | 4.09 | 3.52 |
| 18 | 48.2 | 0.659 | 0.225 | 0.116 | 0.0283 | 0.157 | 4.01 | 3.55 |
| 19 | 56.4 | 0.632 | 0.180 | 0.188 | 0.0268 | 0.140 | 4.06 | 3.59 |
| 20 | 54.8 | 0.688 | 0.184 | 0.127 | 0.0258 | 0.140 | 4.30 | 3.63 |
| 21 | 60.9 | 0.742 | 0.171 | 0.0863 | 0.0291 | 0.140 | 4.37 | 3.71 |
| 22 | 74.5 | 0.743 | 0.129 | 0.128 | 0.0363 | 0.150 | 4.48 | 3.85 |
| 23 | 76.9 | 0.723 | 0.0978 | 0.179 | 0.0350 | 0.154 | 4.59 | 3.93 |
| 24 | 75.2 | 0.692 | 0.0764 | 0.231 | 0.0281 | 0.155 | 4.56 | 4.01 |
| 25 | 81.2 | 0.747 | 0.0709 | 0.182 | 0.0255 | 0.159 | 4.64 | 4.08 |
| 26 | 76.5 | 0.726 | 0.0631 | 0.211 | 0.0240 | 0.154 | 4.69 | 4.14 |
| 27 | 81.6 | 0.739 | 0.0569 | 0.204 | 0.0258 | 0.163 | 4.71 | 4.20 |
| 28 | 89.6 | 0.724 | 0.0450 | 0.231 | 0.0252 | 0.181 | 4.69 | 4.26 |
| 29 | 78.2 | 0.681 | 0.0378 | 0.281 | 0.0218 | 0.164 | 4.70 | 4.29 |
| 30 | 79.6 | 0.635 | 0.0317 | 0.333 | 0.0231 | 0.174 | 4.72 | 4.34 |
| 31 | 83.0 | 0.640 | 0.0279 | 0.332 | 0.0293 | 0.178 | 4.69 | 4.38 |
| 32 | 87.2 | 0.676 | 0.0279 | 0.296 | 0.0257 | 0.184 | 4.77 | 4.48 |
| 33 | 97.4 | 0.613 | 0.0224 | 0.365 | 0.0224 | 0.207 | 4.57 | 4.50 |
| 34 | 116 | 0.353 | 0.0133 | 0.633 | 0.0441 | 0.242 | 4.34 | 4.45 |
| 35 | 127 | 0.592 | 0.00597 | 0.402 | 0.0409 | 0.312 | 3.07 | 4.31 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.497
