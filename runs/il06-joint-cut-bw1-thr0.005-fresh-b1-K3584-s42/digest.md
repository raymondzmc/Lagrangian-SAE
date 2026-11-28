# Digest: il06-joint-cut-bw1-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-bw1-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 6fb839aa49
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the kernel's width is 1.0 of the layer's cut-off in place of 0.5
- config diff from the parent:
  - trainable.mask.bandwidth: 0.5 -> 1.0

## b. Hypothesis and predictions

**Hypothesis**

Round 5: wider was better at every step (0.2907 at width 0.1, 0.2898 at 0.2, 0.2837 at 0.5), which says the thresholds' gradient is limited by noise, not bias. At 128 a layer, seed 42 (validation): baseline 0.3339, kept form 0.2898, the kept form with kernel width 0.5 0.2837; the pass line is 0.2838.

**Predictions**

- below the width-0.5 run by 1% or more if noise still limits at 0.5
- above it if the bias of so wide a kernel (half to one and a half times the threshold) now costs more than the noise it removes

## c. Health flags

- reached the count: yes (active_count 3572 against K 3584, -0.3%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.05% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.277 against train_kl_window_mean 0.285 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.284 | 0.334 [-14.9%] | - | 0.284 [+0.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.274 | 0.318 [-14.0%] | - | 0.273 [+0.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.274 | 0.318 [-13.8%] | - | 0.273 [+0.6%] |
| active_count, final step (neurons per token; nearer K is better) | 3572 | 3584 | - | 3581 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 750: selection numbers at 90% of their final movement
- step 950: spike: one training batch at 1.72 nats against a mean of 0.496 before it
- step 1450: spike: one training batch at 0.910 nats against a mean of 0.400 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 0.905 nats against a mean of 0.334 before it
- step 4400: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.273 nats
- step 5000: multiplier within 1% of its final value (0.102) from here on
- step 5000: kept set never stops changing (final rate 0.199 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.46 | 1.21 | 4290 | 0.270 | 0.00107 | 0.723 | 0.163 | 0.00316 |
| 20 | 0.848 | 0.887 | 4320 | 0.522 | 0.00265 | 0.724 | 0.388 | 0.00694 |
| 40 | 0.567 | 0.608 | 4380 | 0.976 | 0.00719 | 0.729 | 0.797 | 0.0119 |
| 60 | 0.500 | 0.519 | 4260 | 1.39 | 0.0222 | 0.736 | 1.20 | 0.0144 |
| 120 | 0.485 | 0.522 | 3570 | 1.74 | 0.138 | 0.735 | 2.73 | 0.0215 |
| 220 | 0.468 | 0.480 | 3480 | 1.51 | 0.166 | 0.727 | 4.56 | 0.0278 |
| 420 | 0.477 | 0.497 | 3600 | 1.29 | 0.230 | 0.725 | 7.38 | 0.0363 |
| 800 | 0.456 | 0.510 | 3510 | 0.655 | 0.276 | 0.703 | 10.8 | 0.0451 |
| 1450 | 0.396 | 0.426 | 3570 | 0.153 | 0.294 | 0.678 | 13.7 | 0.0512 |
| 2700 | 0.338 | 0.352 | 3540 | 0.111 | 0.303 | 0.648 | 16.3 | 0.0575 |
| 5000 | 0.274 | 0.285 | 3570 | 0.102 | 0.281 | 0.622 | 16.9 | 0.0596 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 122 | 0.496 | 0.308 | 0.197 | 0.0872 | 0.106 | 2.51 | 1.95 |
| 1 | 84.1 | 0.443 | 0.297 | 0.260 | 0.0738 | 0.260 | 3.03 | 2.42 |
| 2 | 79.5 | 0.467 | 0.300 | 0.232 | 0.0734 | 0.282 | 3.23 | 2.60 |
| 3 | 74.4 | 0.542 | 0.255 | 0.203 | 0.0622 | 0.300 | 3.26 | 2.70 |
| 4 | 75.2 | 0.603 | 0.252 | 0.145 | 0.0628 | 0.330 | 3.23 | 2.77 |
| 5 | 86.2 | 0.604 | 0.254 | 0.142 | 0.0575 | 0.313 | 3.25 | 2.75 |
| 6 | 86.6 | 0.653 | 0.247 | 0.101 | 0.0540 | 0.339 | 3.41 | 2.83 |
| 7 | 74.8 | 0.641 | 0.233 | 0.126 | 0.0395 | 0.365 | 3.37 | 2.87 |
| 8 | 75.1 | 0.641 | 0.233 | 0.127 | 0.0348 | 0.399 | 3.43 | 2.87 |
| 9 | 80.6 | 0.629 | 0.214 | 0.157 | 0.0321 | 0.331 | 3.28 | 2.90 |
| 10 | 96.8 | 0.587 | 0.194 | 0.219 | 0.0334 | 0.249 | 3.22 | 2.93 |
| 11 | 95.2 | 0.646 | 0.198 | 0.156 | 0.0281 | 0.237 | 3.29 | 2.94 |
| 12 | 99.6 | 0.640 | 0.194 | 0.166 | 0.0265 | 0.230 | 3.32 | 2.96 |
| 13 | 93.3 | 0.649 | 0.195 | 0.156 | 0.0225 | 0.290 | 3.34 | 3.01 |
| 14 | 109 | 0.666 | 0.179 | 0.155 | 0.0236 | 0.272 | 3.32 | 3.06 |
| 15 | 120 | 0.634 | 0.164 | 0.202 | 0.0281 | 0.219 | 3.30 | 3.14 |
| 16 | 198 | 0.733 | 0.115 | 0.152 | 0.0273 | 0.173 | 3.18 | 3.23 |
| 17 | 145 | 0.719 | 0.104 | 0.177 | 0.0219 | 0.192 | 3.34 | 3.26 |
| 18 | 171 | 0.732 | 0.0937 | 0.175 | 0.0210 | 0.177 | 3.33 | 3.34 |
| 19 | 215 | 0.737 | 0.0712 | 0.192 | 0.0207 | 0.221 | 3.21 | 3.42 |
| 20 | 194 | 0.706 | 0.0584 | 0.236 | 0.0165 | 0.169 | 3.14 | 3.43 |
| 21 | 185 | 0.688 | 0.0416 | 0.271 | 0.0146 | 0.166 | 3.08 | 3.40 |
| 22 | 154 | 0.647 | 0.0372 | 0.316 | 0.0110 | 0.339 | 3.13 | 3.34 |
| 23 | 146 | 0.667 | 0.0345 | 0.299 | 0.00999 | 0.508 | 3.23 | 3.31 |
| 24 | 154 | 0.616 | 0.0270 | 0.357 | 0.00913 | 0.520 | 3.24 | 3.33 |
| 25 | 180 | 0.636 | 0.0281 | 0.336 | 0.00851 | 0.413 | 3.26 | 3.40 |
| 26 | 222 | 0.642 | 0.0258 | 0.332 | 0.0141 | 0.189 | 3.09 | 3.49 |
| 27 | 155 | 0.432 | 0.0114 | 0.557 | 0.0316 | 0.292 | 2.37 | 3.37 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
