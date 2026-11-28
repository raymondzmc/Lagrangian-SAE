# Digest: il06-joint-cut-thr0.0025-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-thr0.0025-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' rate is 0.0025 in place of 0.005 (the count's control unchanged)
- config diff from the parent:
  - optim.lr: 0.005 -> 0.0025

## b. Hypothesis and predictions

**Hypothesis**

The thresholds' rate grid at 128 a layer (0.0025, 0.005, 0.01), the same size as the baseline's grid for its rate; at 64 a layer 0.002 was 4.9% worse than 0.005, with its count 6.6% under K. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- within 3% of the kept form
- 0.005 stays the best of the three; the count ends more than 2% under K

## c. Health flags

- reached the count: no (active_count 3461 against K 3584, -3.4%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.95% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.279 against train_kl_window_mean 0.290 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.290 | 0.334 [-13.1%] | - | 0.290 [+0.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.274 | 0.318 [-14.1%] | - | 0.274 [-0.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.277 | 0.318 [-12.9%] | - | 0.277 [-0.0%] |
| active_count, final step (neurons per token; nearer K is better) | 3461 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: selection numbers at 90% of their final movement
- step 700: spike: one training batch at 1.32 nats against a mean of 0.444 before it
- step 800: spike: one training batch at 1.40 nats against a mean of 0.492 before it
- step 850: spike: one training batch at 1.80 nats against a mean of 0.550 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4950: best validation_kl on the probe batch: 0.275 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.206 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000105)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.45 | 1.22 | 4290 | 0.271 | 0.000442 | 0.722 | 0.164 | 0.00318 |
| 20 | 0.840 | 0.886 | 4320 | 0.520 | 0.00113 | 0.724 | 0.389 | 0.00697 |
| 40 | 0.556 | 0.605 | 4420 | 0.979 | 0.00284 | 0.726 | 0.800 | 0.0119 |
| 60 | 0.498 | 0.515 | 4380 | 1.45 | 0.00642 | 0.728 | 1.19 | 0.0143 |
| 120 | 0.466 | 0.484 | 4100 | 2.60 | 0.0493 | 0.737 | 2.72 | 0.0210 |
| 220 | 0.472 | 0.484 | 3520 | 2.99 | 0.141 | 0.732 | 4.58 | 0.0280 |
| 420 | 0.425 | 0.451 | 3500 | 2.69 | 0.181 | 0.724 | 6.93 | 0.0345 |
| 800 | 0.460 | 0.550 | 3520 | 2.08 | 0.245 | 0.721 | 10.6 | 0.0456 |
| 1450 | 0.404 | 0.424 | 3500 | 0.395 | 0.250 | 0.704 | 13.6 | 0.0516 |
| 2700 | 0.330 | 0.355 | 3540 | 0.138 | 0.247 | 0.692 | 16.4 | 0.0582 |
| 5000 | 0.277 | 0.294 | 3460 | 0 | 0.225 | 0.674 | 17.0 | 0.0601 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 102 | 0.486 | 0.317 | 0.197 | 0.0777 | 0.116 | 2.54 | 2.04 |
| 1 | 92.3 | 0.447 | 0.295 | 0.258 | 0.0673 | 0.203 | 3.07 | 2.44 |
| 2 | 84.8 | 0.471 | 0.297 | 0.232 | 0.0714 | 0.229 | 3.26 | 2.60 |
| 3 | 82.4 | 0.548 | 0.253 | 0.200 | 0.0647 | 0.242 | 3.25 | 2.69 |
| 4 | 85.3 | 0.605 | 0.252 | 0.143 | 0.0604 | 0.267 | 3.21 | 2.76 |
| 5 | 94.9 | 0.607 | 0.253 | 0.140 | 0.0582 | 0.261 | 3.23 | 2.73 |
| 6 | 96.8 | 0.656 | 0.244 | 0.0994 | 0.0507 | 0.273 | 3.39 | 2.81 |
| 7 | 85.0 | 0.645 | 0.231 | 0.124 | 0.0393 | 0.280 | 3.35 | 2.85 |
| 8 | 87.5 | 0.643 | 0.232 | 0.125 | 0.0336 | 0.285 | 3.42 | 2.84 |
| 9 | 90.7 | 0.632 | 0.212 | 0.156 | 0.0311 | 0.244 | 3.27 | 2.86 |
| 10 | 99.0 | 0.585 | 0.196 | 0.218 | 0.0341 | 0.199 | 3.20 | 2.92 |
| 11 | 96.2 | 0.645 | 0.199 | 0.156 | 0.0287 | 0.198 | 3.28 | 2.93 |
| 12 | 98.0 | 0.637 | 0.196 | 0.167 | 0.0269 | 0.203 | 3.32 | 2.95 |
| 13 | 96.8 | 0.650 | 0.195 | 0.156 | 0.0221 | 0.237 | 3.35 | 3.01 |
| 14 | 111 | 0.666 | 0.180 | 0.154 | 0.0234 | 0.227 | 3.33 | 3.07 |
| 15 | 111 | 0.631 | 0.165 | 0.204 | 0.0284 | 0.201 | 3.31 | 3.17 |
| 16 | 143 | 0.722 | 0.121 | 0.158 | 0.0326 | 0.122 | 3.20 | 3.29 |
| 17 | 128 | 0.716 | 0.105 | 0.179 | 0.0234 | 0.182 | 3.39 | 3.34 |
| 18 | 140 | 0.724 | 0.0967 | 0.180 | 0.0234 | 0.154 | 3.38 | 3.42 |
| 19 | 158 | 0.728 | 0.0739 | 0.198 | 0.0258 | 0.133 | 3.24 | 3.51 |
| 20 | 156 | 0.699 | 0.0610 | 0.240 | 0.0195 | 0.135 | 3.17 | 3.52 |
| 21 | 160 | 0.684 | 0.0432 | 0.273 | 0.0162 | 0.147 | 3.11 | 3.47 |
| 22 | 159 | 0.646 | 0.0374 | 0.317 | 0.0108 | 0.271 | 3.15 | 3.38 |
| 23 | 163 | 0.666 | 0.0345 | 0.300 | 0.00898 | 0.355 | 3.25 | 3.34 |
| 24 | 174 | 0.615 | 0.0266 | 0.359 | 0.00816 | 0.368 | 3.25 | 3.35 |
| 25 | 192 | 0.635 | 0.0283 | 0.337 | 0.00826 | 0.326 | 3.27 | 3.43 |
| 26 | 210 | 0.641 | 0.0254 | 0.334 | 0.0142 | 0.206 | 3.10 | 3.51 |
| 27 | 164 | 0.430 | 0.0112 | 0.558 | 0.0296 | 0.229 | 2.37 | 3.39 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
