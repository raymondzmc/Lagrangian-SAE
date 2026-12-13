# Digest: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42

## a. Header

- run: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42
- parent: none
- git commit: beb0ae6f4e
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42**

Parent: `il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s42` (the method on the cluster, 128 a layer, seed 42).
One change: `mask.track_cut: 0.05`. Plan: `plans/archive/2026-12-07-count-control-8b.md`.

**Hypothesis (H1).** On Qwen3-8B the count rises to 2.36 K with the thresholds still at 1 because the correction's
first updates enlarge the activations; the multiplier (peak 22.2) then drives the thresholds past what the budget
needs and the run ends under K. With the cut-off following the batch the units keep their meaning and the control
behaves as on the smaller models.

**Predictions.**
1. Count within 10% of K by step 200 (mean over steps 150 to 200); never above 2 K after step 20.
2. The multiplier's peak in the first 1,000 steps is under 10 (parent: 22.2).
3. The mean threshold ends between 0.8 and 1.3 (parent: about 2.4 to 2.6).
4. Count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02 (parent: about 0.89).
5. Test KL at K below the parent's 0.5642 and below top-k's 0.6150 (same seed).
6. Not predicted either way (it separates H1-with-gain from H3): whether the test KL is more than 2% below the
   tracked cut-off's 0.5505.
(cut here; the rest is in hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4597 against K 4608, -0.2%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.496 against train_kl_window_mean 0.548 over the last 10% of steps (-9.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.539 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.494 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.488 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4597 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 700: spike: one training batch at 4.84 nats against a mean of 0.710 before it
- step 1050: output_share_from_bypass at 90% of its final value
- step 1050: spike: one training batch at 3.19 nats against a mean of 0.778 before it
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: selection numbers at 90% of their final movement
- step 4100: spike: one training batch at 1.57 nats against a mean of 0.556 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4550: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.488 nats
- step 5000: multiplier within 1% of its final value (0.120) from here on
- step 5000: kept set never stops changing (final rate 0.316 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.69 | - | 4640 | - | 0 | 0.535 | 0 | 0 |
| 10 | 3.56 | 4.52 | 7370 | 0.953 | 0.000733 | 0.547 | 0.191 | 0.00392 |
| 20 | 1.25 | 2.23 | 5880 | 1.13 | 0.00220 | 0.645 | 0.530 | 0.00851 |
| 40 | 0.842 | 1.03 | 4990 | 1.25 | 0.00608 | 0.709 | 1.10 | 0.0123 |
| 60 | 0.776 | 0.895 | 4440 | 1.14 | 0.0108 | 0.711 | 1.62 | 0.0152 |
| 120 | 0.702 | 0.791 | 4430 | 1.01 | 0.0246 | 0.705 | 3.58 | 0.0206 |
| 220 | 0.650 | 0.763 | 4550 | 0.643 | 0.0412 | 0.698 | 6.24 | 0.0255 |
| 420 | 0.614 | 0.714 | 4590 | 0.126 | 0.0612 | 0.685 | 9.59 | 0.0292 |
| 800 | 0.891 | 0.847 | 4410 | 0.275 | 0.0924 | 0.676 | 16.0 | 0.0435 |
| 1450 | 0.801 | 0.853 | 4440 | 0.171 | 0.138 | 0.636 | 20.8 | 0.0497 |
| 2700 | 0.675 | 0.700 | 4520 | 0.182 | 0.168 | 0.607 | 24.8 | 0.0516 |
| 5000 | 0.488 | 0.546 | 4600 | 0.120 | 0.176 | 0.587 | 25.9 | 0.0488 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 124 | 0.330 | 0.409 | 0.261 | 0.132 | 0.137 | 3.77 | 3.82 |
| 1 | 68.7 | 0.295 | 0.502 | 0.203 | 0.0888 | 0.134 | 4.24 | 3.18 |
| 2 | 79.9 | 0.458 | 0.369 | 0.173 | 0.0306 | 0.257 | 4.22 | 3.23 |
| 3 | 98.2 | 0.530 | 0.300 | 0.170 | 0.0296 | 0.584 | 4.38 | 3.31 |
| 4 | 111 | 0.428 | 0.237 | 0.336 | 0.0262 | 0.206 | 4.33 | 3.47 |
| 5 | 134 | 0.500 | 0.199 | 0.301 | 0.0279 | 0.142 | 4.32 | 3.55 |
| 6 | 117 | 0.542 | 0.195 | 0.263 | 0.0420 | 0.144 | 4.12 | 3.62 |
| 7 | 111 | 0.609 | 0.226 | 0.165 | 0.0237 | 0.147 | 4.16 | 3.70 |
| 8 | 107 | 0.652 | 0.209 | 0.139 | 0.0331 | 0.154 | 4.14 | 3.69 |
| 9 | 110 | 0.644 | 0.206 | 0.151 | 0.0305 | 0.156 | 4.06 | 3.67 |
| 10 | 105 | 0.625 | 0.207 | 0.168 | 0.0330 | 0.152 | 4.10 | 3.63 |
| 11 | 101 | 0.616 | 0.207 | 0.177 | 0.0334 | 0.156 | 4.08 | 3.60 |
| 12 | 104 | 0.617 | 0.199 | 0.184 | 0.0367 | 0.154 | 3.99 | 3.60 |
| 13 | 107 | 0.636 | 0.211 | 0.154 | 0.0321 | 0.154 | 4.13 | 3.59 |
| 14 | 100 | 0.630 | 0.217 | 0.153 | 0.0358 | 0.155 | 4.09 | 3.60 |
| 15 | 96.5 | 0.651 | 0.223 | 0.126 | 0.0306 | 0.159 | 4.17 | 3.61 |
| 16 | 94.3 | 0.601 | 0.201 | 0.198 | 0.0279 | 0.168 | 4.13 | 3.65 |
| 17 | 97.5 | 0.637 | 0.216 | 0.147 | 0.0279 | 0.159 | 4.17 | 3.71 |
| 18 | 108 | 0.679 | 0.207 | 0.113 | 0.0400 | 0.148 | 4.03 | 3.75 |
| 19 | 120 | 0.652 | 0.168 | 0.180 | 0.0232 | 0.140 | 4.18 | 3.81 |
| 20 | 116 | 0.706 | 0.172 | 0.122 | 0.0232 | 0.140 | 4.37 | 3.84 |
| 21 | 127 | 0.756 | 0.163 | 0.0811 | 0.0306 | 0.144 | 4.39 | 3.89 |
| 22 | 151 | 0.755 | 0.121 | 0.124 | 0.0297 | 0.152 | 4.51 | 3.98 |
| 23 | 152 | 0.734 | 0.0920 | 0.174 | 0.0307 | 0.156 | 4.52 | 4.06 |
| 24 | 146 | 0.704 | 0.0721 | 0.224 | 0.0225 | 0.154 | 4.55 | 4.11 |
| 25 | 154 | 0.757 | 0.0670 | 0.176 | 0.0202 | 0.160 | 4.62 | 4.16 |
| 26 | 144 | 0.738 | 0.0587 | 0.203 | 0.0179 | 0.153 | 4.65 | 4.19 |
| 27 | 150 | 0.754 | 0.0530 | 0.193 | 0.0187 | 0.159 | 4.69 | 4.25 |
| 28 | 160 | 0.741 | 0.0407 | 0.218 | 0.0192 | 0.170 | 4.67 | 4.28 |
| 29 | 142 | 0.700 | 0.0343 | 0.266 | 0.0199 | 0.158 | 4.67 | 4.31 |
| 30 | 146 | 0.660 | 0.0288 | 0.311 | 0.0162 | 0.162 | 4.71 | 4.35 |
| 31 | 153 | 0.670 | 0.0244 | 0.306 | 0.0181 | 0.170 | 4.67 | 4.38 |
| 32 | 162 | 0.705 | 0.0243 | 0.270 | 0.0195 | 0.178 | 4.75 | 4.45 |
| 33 | 178 | 0.644 | 0.0196 | 0.336 | 0.0177 | 0.199 | 4.59 | 4.47 |
| 34 | 205 | 0.390 | 0.0123 | 0.597 | 0.0353 | 0.223 | 4.39 | 4.42 |
| 35 | 218 | 0.617 | 0.00554 | 0.378 | 0.0300 | 0.259 | 3.16 | 4.26 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
- the probe took 2760 of 26100 seconds, over the 10% allowed
- layers whose output is more than half bypass: [1]
