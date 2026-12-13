# Digest: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42

## a. Header

- run: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42
- parent: none
- git commit: 0909de8587
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42**

The method with its cut-off tracked on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the **stable recipe**:
every update's gradient norm clipped at 10, the frozen model in half precision, Adam's fused step, the lean probe,
the sliced gradients; the correction at 3e-5 as before. Compared with
`il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42` on the same seed. Plan: `plans/archive/2026-12-08-large-models.md`.

**Why.** Qwen3-8B's runs of 5 to 8 Dec were not clipped. Their logs show what broke Qwen3-14B: single updates with
gradients 20 to 200 times the median, after which two top-k runs spent hundreds of updates at 3.9 and 5.0 nats and
one run of the method collapsed. A comparison in which some baselines went through that is not a fair one, and the
method's remaining seeds would be exposed to it. This pair is the check, before the cluster runs it on three seeds,
that the method is still the best arm when every arm is clipped. 128 a layer is where its margin over the cut-off
was thinnest without the clip (2.5%).

First-recipe numbers on this seed, test KL at exactly K: top-k 0.6150 (through an excursion), tracked cut-off 0.5505,
the method tracked 0.5370.

**Predictions.**
(cut here; the rest is in hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4568 against K 4608, -0.9%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.481 against train_kl_window_mean 0.550 over the last 10% of steps (-12.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.542 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.488 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.478 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4568 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1250: output_share_from_bypass at 90% of its final value
- step 1900: spike: one training batch at 1.94 nats against a mean of 0.735 before it
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 2.18 nats against a mean of 0.759 before it
- step 2200: selection numbers at 90% of their final movement
- step 2500: spike: one training batch at 2.04 nats against a mean of 0.710 before it
- step 4650: best validation_kl on the probe batch: 0.472 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0981) from here on
- step 5000: kept set never stops changing (final rate 0.296 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.70 | - | 4700 | - | 0 | 0.533 | 0 | 0 |
| 10 | 3.96 | 4.70 | 7250 | 0.943 | 0.000711 | 0.549 | 0.177 | 0.00351 |
| 20 | 1.26 | 2.56 | 6000 | 1.25 | 0.00220 | 0.631 | 0.523 | 0.00811 |
| 40 | 0.793 | 0.981 | 4740 | 1.33 | 0.00818 | 0.712 | 1.34 | 0.0144 |
| 60 | 0.804 | 0.906 | 4370 | 1.26 | 0.0165 | 0.703 | 2.29 | 0.0184 |
| 120 | 0.768 | 0.885 | 4550 | 1.06 | 0.0357 | 0.719 | 5.36 | 0.0273 |
| 220 | 0.748 | 0.891 | 4430 | 0.596 | 0.0535 | 0.706 | 8.65 | 0.0329 |
| 420 | 0.701 | 0.846 | 4550 | 0.0982 | 0.0758 | 0.685 | 12.4 | 0.0366 |
| 800 | 0.720 | 0.807 | 4520 | 0.227 | 0.103 | 0.661 | 17.1 | 0.0420 |
| 1450 | 0.656 | 0.769 | 4580 | 0.181 | 0.133 | 0.631 | 22.0 | 0.0475 |
| 2700 | 0.604 | 0.677 | 4470 | 0.155 | 0.161 | 0.596 | 26.5 | 0.0520 |
| 5000 | 0.478 | 0.544 | 4570 | 0.0981 | 0.169 | 0.576 | 27.5 | 0.0511 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 108 | 0.317 | 0.425 | 0.258 | 0.129 | 0.129 | 4.02 | 4.01 |
| 1 | 71.6 | 0.338 | 0.416 | 0.247 | 0.0357 | 0.157 | 4.31 | 3.56 |
| 2 | 71.9 | 0.476 | 0.355 | 0.169 | 0.0471 | 0.174 | 4.12 | 3.56 |
| 3 | 83.4 | 0.525 | 0.314 | 0.161 | 0.0315 | 0.160 | 4.43 | 3.61 |
| 4 | 102 | 0.428 | 0.260 | 0.312 | 0.0372 | 0.175 | 4.63 | 3.74 |
| 5 | 127 | 0.504 | 0.218 | 0.278 | 0.0318 | 0.153 | 4.60 | 3.85 |
| 6 | 111 | 0.541 | 0.210 | 0.249 | 0.0417 | 0.155 | 4.47 | 3.89 |
| 7 | 105 | 0.605 | 0.241 | 0.154 | 0.0231 | 0.158 | 4.54 | 3.95 |
| 8 | 103 | 0.649 | 0.222 | 0.130 | 0.0342 | 0.169 | 4.52 | 3.98 |
| 9 | 102 | 0.629 | 0.224 | 0.147 | 0.0303 | 0.174 | 4.51 | 3.99 |
| 10 | 101 | 0.617 | 0.222 | 0.161 | 0.0388 | 0.170 | 4.53 | 3.98 |
| 11 | 97.9 | 0.608 | 0.224 | 0.168 | 0.0330 | 0.174 | 4.52 | 3.97 |
| 12 | 101 | 0.614 | 0.212 | 0.174 | 0.0341 | 0.170 | 4.53 | 3.98 |
| 13 | 105 | 0.627 | 0.227 | 0.146 | 0.0312 | 0.166 | 4.63 | 3.98 |
| 14 | 100 | 0.629 | 0.230 | 0.141 | 0.0323 | 0.170 | 4.63 | 3.99 |
| 15 | 96.0 | 0.644 | 0.239 | 0.118 | 0.0299 | 0.174 | 4.68 | 4.00 |
| 16 | 93.6 | 0.594 | 0.218 | 0.188 | 0.0273 | 0.181 | 4.68 | 4.04 |
| 17 | 97.5 | 0.623 | 0.237 | 0.140 | 0.0283 | 0.169 | 4.69 | 4.07 |
| 18 | 108 | 0.668 | 0.228 | 0.105 | 0.0265 | 0.158 | 4.52 | 4.09 |
| 19 | 123 | 0.649 | 0.182 | 0.169 | 0.0243 | 0.147 | 4.59 | 4.12 |
| 20 | 119 | 0.699 | 0.186 | 0.114 | 0.0233 | 0.147 | 4.73 | 4.15 |
| 21 | 129 | 0.751 | 0.171 | 0.0780 | 0.0246 | 0.151 | 4.70 | 4.19 |
| 22 | 155 | 0.755 | 0.129 | 0.116 | 0.0305 | 0.162 | 4.69 | 4.28 |
| 23 | 155 | 0.735 | 0.0994 | 0.166 | 0.0299 | 0.160 | 4.71 | 4.34 |
| 24 | 150 | 0.711 | 0.0775 | 0.212 | 0.0233 | 0.160 | 4.71 | 4.38 |
| 25 | 157 | 0.762 | 0.0717 | 0.167 | 0.0223 | 0.164 | 4.77 | 4.39 |
| 26 | 147 | 0.743 | 0.0635 | 0.194 | 0.0192 | 0.156 | 4.79 | 4.42 |
| 27 | 154 | 0.758 | 0.0560 | 0.186 | 0.0190 | 0.162 | 4.81 | 4.44 |
| 28 | 163 | 0.745 | 0.0430 | 0.212 | 0.0202 | 0.174 | 4.80 | 4.46 |
| 29 | 145 | 0.706 | 0.0356 | 0.258 | 0.0176 | 0.160 | 4.80 | 4.47 |
| 30 | 149 | 0.666 | 0.0291 | 0.305 | 0.0167 | 0.167 | 4.83 | 4.49 |
| 31 | 157 | 0.676 | 0.0249 | 0.299 | 0.0200 | 0.176 | 4.85 | 4.52 |
| 32 | 167 | 0.712 | 0.0240 | 0.264 | 0.0200 | 0.183 | 4.88 | 4.57 |
| 33 | 182 | 0.654 | 0.0194 | 0.327 | 0.0179 | 0.203 | 4.77 | 4.59 |
| 34 | 210 | 0.401 | 0.0120 | 0.587 | 0.0340 | 0.229 | 4.55 | 4.53 |
| 35 | 222 | 0.586 | 0.00571 | 0.408 | 0.0378 | 0.261 | 3.40 | 4.36 |

## h. Anomalies

- the probe took 2050 of 9860 seconds, over the 10% allowed
