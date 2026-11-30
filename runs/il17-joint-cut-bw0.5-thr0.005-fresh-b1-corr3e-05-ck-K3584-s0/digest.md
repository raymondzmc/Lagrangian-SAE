# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K3584-s0

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-ck-K3584-s0
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 3555 against K 3584, -0.8%)
- NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.35% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.341 against train_kl_window_mean 0.358 over the last 10% of steps (-4.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.365 | 0.365 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.334 | 0.334 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.333 | 0.333 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3555 | 3555 | - | - |
| trained numbers (count) | 235110400 | 235110400 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: selection numbers at 90% of their final movement
- step 2000: output_share_from_bypass at 90% of its final value
- step 2100: spike: one training batch at 2.33 nats against a mean of 0.406 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 1.89 nats against a mean of 0.417 before it
- step 3450: correction_update_to_weight_ratio under 1e-4 from here on
- step 3900: spike: one training batch at 2.07 nats against a mean of 0.363 before it
- step 5000: best validation_kl on the probe batch: 0.333 nats
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0674) from here on
- step 5000: kept set never stops changing (final rate 0.270 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.79 | - | 3310 | - | 0 | 0.733 | 0 | 0 |
| 10 | 2.06 | 2.85 | 3650 | 0.257 | 0.000850 | 0.734 | 0.0808 | 0.000469 |
| 20 | 1.36 | 1.73 | 4570 | 0.604 | 0.00229 | 0.678 | 0.233 | 0.00128 |
| 40 | 0.779 | 0.903 | 4940 | 1.47 | 0.00577 | 0.652 | 0.495 | 0.00233 |
| 60 | 0.637 | 0.691 | 5170 | 2.48 | 0.0118 | 0.632 | 0.736 | 0.00309 |
| 120 | 0.521 | 0.585 | 4490 | 4.74 | 0.0904 | 0.668 | 1.39 | 0.00453 |
| 220 | 0.539 | 0.595 | 3450 | 5.25 | 0.245 | 0.660 | 2.26 | 0.00622 |
| 420 | 0.501 | 0.512 | 3330 | 4.17 | 0.284 | 0.648 | 3.48 | 0.00785 |
| 800 | 0.439 | 0.474 | 3320 | 1.74 | 0.309 | 0.643 | 5.16 | 0.00928 |
| 1450 | 0.402 | 0.433 | 3520 | 0.125 | 0.301 | 0.640 | 7.16 | 0.0105 |
| 2700 | 0.376 | 0.390 | 3460 | 0.0112 | 0.346 | 0.629 | 9.61 | 0.0123 |
| 5000 | 0.333 | 0.365 | 3550 | 0.0674 | 0.336 | 0.615 | 10.2 | 0.0126 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 84.6 | 0.603 | 0.151 | 0.246 | 0.0510 | 0.182 | 1.11 | 1.08 |
| 1 | 98.5 | 0.479 | 0.140 | 0.382 | 0.0407 | 0.240 | 1.56 | 1.43 |
| 2 | 88.8 | 0.604 | 0.146 | 0.250 | 0.0484 | 0.317 | 1.72 | 1.49 |
| 3 | 86.0 | 0.536 | 0.111 | 0.353 | 0.0564 | 0.346 | 1.74 | 1.52 |
| 4 | 86.7 | 0.660 | 0.121 | 0.219 | 0.0524 | 0.358 | 1.81 | 1.54 |
| 5 | 99.9 | 0.717 | 0.117 | 0.166 | 0.0524 | 0.317 | 1.68 | 1.54 |
| 6 | 104 | 0.749 | 0.113 | 0.138 | 0.0502 | 0.347 | 1.91 | 1.62 |
| 7 | 80.3 | 0.728 | 0.115 | 0.157 | 0.0422 | 0.369 | 1.85 | 1.66 |
| 8 | 89.9 | 0.747 | 0.107 | 0.146 | 0.0376 | 0.371 | 1.90 | 1.68 |
| 9 | 88.5 | 0.706 | 0.0918 | 0.202 | 0.0369 | 0.296 | 1.93 | 1.72 |
| 10 | 101 | 0.615 | 0.0716 | 0.314 | 0.0346 | 0.252 | 1.89 | 1.76 |
| 11 | 92.4 | 0.729 | 0.0803 | 0.191 | 0.0317 | 0.248 | 1.79 | 1.76 |
| 12 | 88.2 | 0.746 | 0.0866 | 0.168 | 0.0296 | 0.251 | 1.81 | 1.80 |
| 13 | 92.3 | 0.751 | 0.0828 | 0.166 | 0.0236 | 0.276 | 1.84 | 1.82 |
| 14 | 106 | 0.779 | 0.0732 | 0.148 | 0.0203 | 0.264 | 1.79 | 1.83 |
| 15 | 111 | 0.736 | 0.0685 | 0.195 | 0.0215 | 0.240 | 1.86 | 1.91 |
| 16 | 183 | 0.822 | 0.0382 | 0.139 | 0.0240 | 0.169 | 2.05 | 1.95 |
| 17 | 133 | 0.753 | 0.0293 | 0.218 | 0.0163 | 0.225 | 2.12 | 1.93 |
| 18 | 144 | 0.764 | 0.0244 | 0.212 | 0.0152 | 0.222 | 2.05 | 1.95 |
| 19 | 165 | 0.775 | 0.0160 | 0.209 | 0.0150 | 0.200 | 2.05 | 1.96 |
| 20 | 153 | 0.718 | 0.0127 | 0.270 | 0.0116 | 0.257 | 2.19 | 2.13 |
| 21 | 158 | 0.721 | 0.00958 | 0.269 | 0.00853 | 0.336 | 2.21 | 2.15 |
| 22 | 166 | 0.679 | 0.00798 | 0.313 | 0.00608 | 0.532 | 2.27 | 2.21 |
| 23 | 176 | 0.685 | 0.00714 | 0.307 | 0.00373 | 0.688 | 2.31 | 2.18 |
| 24 | 185 | 0.607 | 0.00502 | 0.388 | 0.00469 | 0.677 | 2.22 | 2.17 |
| 25 | 208 | 0.617 | 0.00419 | 0.379 | 0.00545 | 0.627 | 2.24 | 2.18 |
| 26 | 214 | 0.503 | 0.00318 | 0.494 | 0.00947 | 0.489 | 2.08 | 2.19 |
| 27 | 171 | 0.415 | 0.00106 | 0.584 | 0.0113 | 0.310 | 1.44 | 2.06 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
