# Digest: il06-joint-fresh-b1-lr0.0001-K7168-s42

## a. Header

- run: il06-joint-fresh-b1-lr0.0001-K7168-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 256 neurons a layer on average (K = 7168) in place of 64; thresholds at 0.1, the correction at 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 7168.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 7168.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 7168.0

## b. Hypothesis and predictions

**Hypothesis**

Reference: the joint arm at 256 a layer.

**Predictions**

- not above il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- at 32 a layer the lead is at least the 64-a-layer one; at 256 it is smaller (the 5% result)

## c. Health flags

- reached the count: yes (active_count 7146 against K 7168, -0.3%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.28% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.241 against train_kl_window_mean 0.247 over the last 10% of steps (-2.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.250 | 0.261 [-4.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.238 | 0.247 [-3.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.239 | 0.247 [-3.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7146 | 7168 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1600: selection numbers at 90% of their final movement
- step 1600: output_share_from_bypass at 90% of its final value
- step 1600: spike: one training batch at 1.21 nats against a mean of 0.350 before it
- step 1850: spike: one training batch at 0.981 nats against a mean of 0.360 before it
- step 2050: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 0.838 nats against a mean of 0.299 before it
- step 3650: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.239 nats
- step 5000: multiplier within 1% of its final value (0.0429) from here on
- step 5000: kept set never stops changing (final rate 0.184 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.82 | - | 7210 | - | 0 | 0.358 | 0 | 0 |
| 10 | 1.12 | 1.44 | 9620 | 0.490 | 0.00900 | 0.357 | 0.160 | 0.00343 |
| 20 | 0.729 | 0.956 | 9670 | 0.949 | 0.0243 | 0.365 | 0.384 | 0.00716 |
| 40 | 0.514 | 0.626 | 8660 | 1.41 | 0.0916 | 0.408 | 0.788 | 0.0119 |
| 60 | 0.465 | 0.486 | 7060 | 1.39 | 0.204 | 0.451 | 1.12 | 0.0139 |
| 120 | 0.384 | 0.411 | 7140 | 1.17 | 0.320 | 0.477 | 2.40 | 0.0184 |
| 220 | 0.375 | 0.374 | 7200 | 1.01 | 0.449 | 0.491 | 3.93 | 0.0227 |
| 420 | 0.357 | 0.360 | 6910 | 0.722 | 0.616 | 0.504 | 6.03 | 0.0287 |
| 800 | 0.342 | 0.361 | 7070 | 0.323 | 0.803 | 0.501 | 8.92 | 0.0362 |
| 1450 | 0.358 | 0.386 | 7120 | 0.178 | 0.994 | 0.490 | 12.2 | 0.0449 |
| 2700 | 0.316 | 0.317 | 7150 | 0.0992 | 1.15 | 0.499 | 15.4 | 0.0529 |
| 5000 | 0.239 | 0.247 | 7150 | 0.0429 | 1.13 | 0.531 | 16.0 | 0.0541 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 303 | 0.521 | 0.280 | 0.199 | 0.0688 | 0.570 | 2.09 | 1.77 |
| 1 | 210 | 0.462 | 0.281 | 0.257 | 0.0663 | 0.874 | 2.85 | 2.33 |
| 2 | 219 | 0.496 | 0.272 | 0.231 | 0.0695 | 0.769 | 3.01 | 2.42 |
| 3 | 207 | 0.559 | 0.237 | 0.204 | 0.0579 | 0.837 | 3.07 | 2.52 |
| 4 | 213 | 0.621 | 0.233 | 0.146 | 0.0574 | 0.770 | 3.02 | 2.56 |
| 5 | 239 | 0.631 | 0.229 | 0.140 | 0.0493 | 0.707 | 2.99 | 2.50 |
| 6 | 223 | 0.675 | 0.224 | 0.102 | 0.0440 | 0.757 | 3.17 | 2.58 |
| 7 | 187 | 0.652 | 0.222 | 0.126 | 0.0336 | 0.769 | 3.08 | 2.62 |
| 8 | 170 | 0.658 | 0.214 | 0.128 | 0.0325 | 0.794 | 3.15 | 2.61 |
| 9 | 185 | 0.647 | 0.196 | 0.156 | 0.0280 | 0.857 | 3.06 | 2.64 |
| 10 | 221 | 0.608 | 0.176 | 0.217 | 0.0288 | 0.909 | 2.97 | 2.69 |
| 11 | 238 | 0.673 | 0.177 | 0.150 | 0.0223 | 0.888 | 3.06 | 2.70 |
| 12 | 258 | 0.672 | 0.171 | 0.158 | 0.0212 | 0.868 | 3.09 | 2.72 |
| 13 | 227 | 0.677 | 0.172 | 0.150 | 0.0177 | 0.941 | 3.09 | 2.76 |
| 14 | 243 | 0.690 | 0.161 | 0.149 | 0.0190 | 0.992 | 3.10 | 2.81 |
| 15 | 259 | 0.659 | 0.149 | 0.192 | 0.0231 | 0.989 | 3.09 | 2.93 |
| 16 | 403 | 0.752 | 0.102 | 0.146 | 0.0202 | 0.977 | 3.05 | 3.00 |
| 17 | 279 | 0.729 | 0.0963 | 0.175 | 0.0186 | 1.05 | 3.17 | 3.05 |
| 18 | 310 | 0.744 | 0.0841 | 0.172 | 0.0162 | 1.15 | 3.21 | 3.08 |
| 19 | 391 | 0.749 | 0.0618 | 0.189 | 0.0149 | 1.16 | 3.06 | 3.17 |
| 20 | 341 | 0.715 | 0.0503 | 0.235 | 0.0121 | 1.30 | 3.00 | 3.18 |
| 21 | 306 | 0.690 | 0.0363 | 0.274 | 0.0110 | 1.62 | 3.00 | 3.22 |
| 22 | 237 | 0.648 | 0.0334 | 0.319 | 0.00897 | 1.99 | 3.05 | 3.20 |
| 23 | 206 | 0.666 | 0.0315 | 0.303 | 0.00839 | 2.38 | 3.16 | 3.18 |
| 24 | 219 | 0.614 | 0.0249 | 0.361 | 0.00772 | 2.47 | 3.17 | 3.22 |
| 25 | 267 | 0.641 | 0.0255 | 0.334 | 0.00690 | 2.41 | 3.19 | 3.30 |
| 26 | 353 | 0.648 | 0.0237 | 0.328 | 0.0108 | 2.34 | 3.01 | 3.36 |
| 27 | 232 | 0.428 | 0.0103 | 0.562 | 0.0293 | 3.59 | 2.33 | 3.26 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
