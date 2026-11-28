# Digest: il06-joint-cut-bw0.1-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-bw0.1-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the kernel's width is 0.1 of the layer's cut-off in place of 0.2
- config diff from the parent:
  - trainable.mask.bandwidth: 0.2 -> 0.1

## b. Hypothesis and predictions

**Hypothesis**

B2 found a threshold's gradient from one batch has about a seventieth of its noise's power as signal: a narrower kernel is a less biased and noisier estimate. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- wider is better if noise is what limits the thresholds: 0.5 below the kept form, 0.1 above it
- the opposite order if bias is the limit
- within 1% of the kept form either way: the width is not a lever

## c. Health flags

- reached the count: no (active_count 3499 against K 3584, -2.4%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.287 against train_kl_window_mean 0.290 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.291 | 0.334 [-13.0%] | - | 0.290 [+0.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.284 | 0.318 [-10.9%] | - | 0.274 [+3.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.285 | 0.318 [-10.4%] | - | 0.277 [+2.9%] |
| active_count, final step (neurons per token; nearer K is better) | 3499 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: spike: one training batch at 1.01 nats against a mean of 0.465 before it
- step 900: selection numbers at 90% of their final movement
- step 950: spike: one training batch at 1.19 nats against a mean of 0.482 before it
- step 1050: spike: one training batch at 0.967 nats against a mean of 0.461 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4900: best validation_kl on the probe batch: 0.280 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.198 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000101)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.48 | 1.22 | 4290 | 0.270 | 0.000828 | 0.722 | 0.164 | 0.00318 |
| 20 | 0.842 | 0.887 | 4320 | 0.523 | 0.00215 | 0.725 | 0.389 | 0.00697 |
| 40 | 0.558 | 0.609 | 4420 | 0.983 | 0.00541 | 0.727 | 0.801 | 0.0118 |
| 60 | 0.492 | 0.517 | 4370 | 1.45 | 0.0112 | 0.729 | 1.19 | 0.0143 |
| 120 | 0.479 | 0.498 | 3880 | 2.38 | 0.0716 | 0.739 | 2.73 | 0.0212 |
| 220 | 0.476 | 0.490 | 3440 | 2.30 | 0.144 | 0.726 | 4.58 | 0.0283 |
| 420 | 0.455 | 0.454 | 3480 | 1.98 | 0.182 | 0.714 | 6.92 | 0.0344 |
| 800 | 0.424 | 0.455 | 3500 | 1.28 | 0.230 | 0.704 | 10.1 | 0.0432 |
| 1450 | 0.421 | 0.429 | 3500 | 0.312 | 0.271 | 0.683 | 13.7 | 0.0516 |
| 2700 | 0.349 | 0.359 | 3520 | 0.0497 | 0.278 | 0.664 | 16.5 | 0.0586 |
| 5000 | 0.285 | 0.291 | 3500 | 0 | 0.260 | 0.639 | 17.1 | 0.0603 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 111 | 0.478 | 0.330 | 0.192 | 0.0995 | 0.153 | 2.82 | 2.22 |
| 1 | 95.5 | 0.452 | 0.297 | 0.251 | 0.0882 | 0.237 | 3.23 | 2.49 |
| 2 | 87.7 | 0.700 | 0.170 | 0.130 | 0.0710 | 0.254 | 3.28 | 2.60 |
| 3 | 84.3 | 0.543 | 0.256 | 0.202 | 0.0627 | 0.263 | 3.28 | 2.68 |
| 4 | 85.2 | 0.602 | 0.254 | 0.143 | 0.0609 | 0.286 | 3.23 | 2.74 |
| 5 | 94.1 | 0.603 | 0.256 | 0.141 | 0.0575 | 0.283 | 3.24 | 2.70 |
| 6 | 95.5 | 0.651 | 0.249 | 0.101 | 0.0530 | 0.295 | 3.40 | 2.79 |
| 7 | 82.9 | 0.640 | 0.234 | 0.126 | 0.0392 | 0.308 | 3.37 | 2.82 |
| 8 | 85.1 | 0.640 | 0.234 | 0.127 | 0.0351 | 0.316 | 3.42 | 2.82 |
| 9 | 89.2 | 0.629 | 0.214 | 0.157 | 0.0318 | 0.270 | 3.29 | 2.84 |
| 10 | 99.2 | 0.584 | 0.196 | 0.220 | 0.0332 | 0.237 | 3.21 | 2.90 |
| 11 | 94.8 | 0.641 | 0.202 | 0.157 | 0.0289 | 0.234 | 3.30 | 2.92 |
| 12 | 96.1 | 0.633 | 0.198 | 0.169 | 0.0264 | 0.239 | 3.33 | 2.95 |
| 13 | 94.7 | 0.645 | 0.197 | 0.158 | 0.0221 | 0.273 | 3.35 | 3.00 |
| 14 | 108 | 0.661 | 0.182 | 0.157 | 0.0240 | 0.259 | 3.35 | 3.05 |
| 15 | 110 | 0.627 | 0.167 | 0.206 | 0.0289 | 0.236 | 3.32 | 3.14 |
| 16 | 160 | 0.724 | 0.119 | 0.157 | 0.0312 | 0.167 | 3.19 | 3.27 |
| 17 | 131 | 0.715 | 0.105 | 0.180 | 0.0233 | 0.215 | 3.37 | 3.31 |
| 18 | 147 | 0.724 | 0.0967 | 0.180 | 0.0227 | 0.192 | 3.35 | 3.39 |
| 19 | 179 | 0.729 | 0.0735 | 0.197 | 0.0243 | 0.195 | 3.23 | 3.49 |
| 20 | 170 | 0.701 | 0.0604 | 0.239 | 0.0187 | 0.183 | 3.16 | 3.49 |
| 21 | 167 | 0.683 | 0.0429 | 0.274 | 0.0159 | 0.190 | 3.10 | 3.45 |
| 22 | 156 | 0.646 | 0.0375 | 0.317 | 0.0111 | 0.307 | 3.14 | 3.37 |
| 23 | 155 | 0.665 | 0.0348 | 0.300 | 0.00932 | 0.403 | 3.24 | 3.32 |
| 24 | 165 | 0.613 | 0.0271 | 0.360 | 0.00837 | 0.414 | 3.25 | 3.34 |
| 25 | 184 | 0.634 | 0.0285 | 0.338 | 0.00835 | 0.366 | 3.27 | 3.42 |
| 26 | 212 | 0.639 | 0.0260 | 0.335 | 0.0145 | 0.236 | 3.10 | 3.51 |
| 27 | 160 | 0.431 | 0.0115 | 0.558 | 0.0306 | 0.269 | 2.42 | 3.39 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
