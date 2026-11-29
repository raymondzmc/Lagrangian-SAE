# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b4-K3584-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b4-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 20000 steps; mask kind threshold; correction recon_skip
- change from the parent: 160,000 contexts in place of 40,000, every context read once
- config diff from the parent:
  - optim.train_contexts: 40000 -> 160000
  - trainable.mask.average_from_step: 4750 -> 19000

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, F: the frozen form at 160,000 contexts at 128 a layer on Qwen3-0.6B. Seed 42.

**Predictions**

- the lead over top-k at the same tokens stays near the 14.5% of 40,000 contexts on this seed (at 64 a layer it stayed: 16.8% then 16.1%)
- still improving at the end

## c. Health flags

- reached the count: yes (active_count 3567 against K 3584, -0.5%)
- NaN or spike: yes (0 non-finite values, 27 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.99% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.231 against train_kl_window_mean 0.238 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.235 | 0.273 [-13.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.227 | 0.270 [-15.7%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.226 | 0.270 [-16.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3567 | 3584 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 20000 | 20000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1250: spike: one training batch at 1.62 nats against a mean of 0.436 before it
- step 1600: spike: one training batch at 1.64 nats against a mean of 0.430 before it
- step 2500: selection numbers at 90% of their final movement
- step 7150: output_share_from_bypass at 90% of its final value
- step 7650: re-mixing matrix at 90% of its final change
- step 8200: bypass matrix at 90% of its final norm
- step 14200: spike: one training batch at 0.962 nats against a mean of 0.260 before it
- step 19050: active_count within 1% of K from here on
- step 19100: correction_update_to_weight_ratio under 1e-4 from here on
- step 19850: best validation_kl on the probe batch: 0.226 nats
- step 20000: multiplier within 1% of its final value (0.107) from here on
- step 20000: kept set never stops changing (final rate 0.160 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.47 | 1.22 | 4290 | 0.272 | 0.000970 | 0.721 | 0.164 | 0.00317 |
| 20 | 0.849 | 0.887 | 4320 | 0.531 | 0.00244 | 0.724 | 0.389 | 0.00696 |
| 50 | 0.516 | 0.556 | 4400 | 1.23 | 0.00991 | 0.726 | 0.988 | 0.0130 |
| 100 | 0.486 | 0.497 | 3840 | 1.91 | 0.0754 | 0.743 | 2.18 | 0.0189 |
| 210 | 0.476 | 0.495 | 3460 | 1.73 | 0.154 | 0.727 | 4.40 | 0.0272 |
| 450 | 0.434 | 0.460 | 3550 | 1.30 | 0.189 | 0.718 | 7.18 | 0.0351 |
| 950 | 0.450 | 0.479 | 3540 | 0.687 | 0.287 | 0.699 | 11.7 | 0.0475 |
| 2050 | 0.416 | 0.428 | 3540 | 0.142 | 0.333 | 0.663 | 17.6 | 0.0613 |
| 4350 | 0.363 | 0.385 | 3600 | 0.165 | 0.390 | 0.629 | 24.7 | 0.0767 |
| 9350 | 0.318 | 0.327 | 3580 | 0.117 | 0.424 | 0.591 | 32.5 | 0.0939 |
| 20000 | 0.226 | 0.240 | 3570 | 0.107 | 0.389 | 0.548 | 34.2 | 0.0991 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 118 | 0.383 | 0.466 | 0.151 | 0.129 | 0.174 | 7.09 | 4.63 |
| 1 | 57.7 | 0.397 | 0.417 | 0.186 | 0.124 | 0.552 | 6.82 | 4.75 |
| 2 | 61.9 | 0.419 | 0.403 | 0.177 | 0.107 | 0.546 | 7.08 | 4.88 |
| 3 | 57.0 | 0.487 | 0.364 | 0.149 | 0.0984 | 0.548 | 6.94 | 5.36 |
| 4 | 58.0 | 0.548 | 0.334 | 0.118 | 0.0841 | 0.582 | 6.69 | 5.64 |
| 5 | 71.5 | 0.531 | 0.345 | 0.124 | 0.0796 | 0.501 | 6.99 | 5.58 |
| 6 | 74.6 | 0.567 | 0.346 | 0.0862 | 0.0793 | 0.522 | 7.17 | 5.83 |
| 7 | 63.8 | 0.564 | 0.327 | 0.109 | 0.0573 | 0.556 | 7.23 | 5.87 |
| 8 | 65.3 | 0.554 | 0.334 | 0.112 | 0.0541 | 0.574 | 7.28 | 5.87 |
| 9 | 71.3 | 0.551 | 0.310 | 0.140 | 0.0484 | 0.455 | 6.99 | 5.96 |
| 10 | 86.8 | 0.524 | 0.282 | 0.194 | 0.0459 | 0.332 | 6.79 | 6.01 |
| 11 | 87.7 | 0.561 | 0.297 | 0.142 | 0.0396 | 0.290 | 6.91 | 6.07 |
| 12 | 88.3 | 0.551 | 0.297 | 0.152 | 0.0339 | 0.287 | 7.00 | 6.17 |
| 13 | 81.1 | 0.547 | 0.310 | 0.144 | 0.0329 | 0.351 | 7.00 | 6.29 |
| 14 | 99.5 | 0.569 | 0.285 | 0.146 | 0.0353 | 0.341 | 6.88 | 6.39 |
| 15 | 119 | 0.558 | 0.248 | 0.193 | 0.0420 | 0.281 | 6.77 | 6.57 |
| 16 | 212 | 0.652 | 0.191 | 0.157 | 0.0380 | 0.282 | 6.23 | 6.84 |
| 17 | 158 | 0.681 | 0.159 | 0.160 | 0.0294 | 0.267 | 6.41 | 6.89 |
| 18 | 196 | 0.694 | 0.145 | 0.161 | 0.0248 | 0.269 | 6.27 | 6.89 |
| 19 | 254 | 0.710 | 0.110 | 0.179 | 0.0239 | 0.349 | 5.89 | 7.02 |
| 20 | 226 | 0.684 | 0.0928 | 0.224 | 0.0192 | 0.275 | 5.64 | 6.95 |
| 21 | 210 | 0.672 | 0.0664 | 0.262 | 0.0171 | 0.251 | 5.51 | 6.81 |
| 22 | 160 | 0.631 | 0.0624 | 0.306 | 0.0134 | 0.331 | 5.50 | 6.57 |
| 23 | 140 | 0.645 | 0.0602 | 0.295 | 0.0130 | 0.546 | 5.67 | 6.45 |
| 24 | 149 | 0.599 | 0.0490 | 0.352 | 0.0118 | 0.532 | 5.69 | 6.52 |
| 25 | 186 | 0.626 | 0.0580 | 0.316 | 0.0118 | 0.365 | 5.67 | 6.80 |
| 26 | 251 | 0.620 | 0.0534 | 0.327 | 0.0211 | 0.222 | 5.33 | 7.23 |
| 27 | 164 | 0.369 | 0.0270 | 0.604 | 0.130 | 0.297 | 4.67 | 7.27 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
