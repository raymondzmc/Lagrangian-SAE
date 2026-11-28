# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the kernel's width is 0.5 of the layer's cut-off in place of 0.2
- config diff from the parent:
  - trainable.mask.bandwidth: 0.2 -> 0.5

## b. Hypothesis and predictions

**Hypothesis**

B2 found a threshold's gradient from one batch has about a seventieth of its noise's power as signal: a wider kernel gives each threshold a gradient from more tokens (less noise, more bias). At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- wider is better if noise is what limits the thresholds: 0.5 below the kept form, 0.1 above it
- the opposite order if bias is the limit
- within 1% of the kept form either way: the width is not a lever

## c. Health flags

- reached the count: yes (active_count 3581 against K 3584, -0.1%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.51% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.276 against train_kl_window_mean 0.284 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.284 | 0.334 [-15.0%] | - | 0.290 [-2.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.273 | 0.318 [-14.3%] | - | 0.274 [-0.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.273 | 0.318 [-14.3%] | - | 0.277 [-1.6%] |
| active_count, final step (neurons per token; nearer K is better) | 3581 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 410: spike: one training batch at 1.30 nats against a mean of 0.482 before it
- step 750: selection numbers at 90% of their final movement
- step 800: spike: one training batch at 1.32 nats against a mean of 0.477 before it
- step 900: spike: one training batch at 1.45 nats against a mean of 0.515 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4050: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.273 nats
- step 5000: multiplier within 1% of its final value (0.0646) from here on
- step 5000: kept set never stops changing (final rate 0.204 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000106)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.47 | 1.22 | 4290 | 0.272 | 0.000970 | 0.721 | 0.164 | 0.00317 |
| 20 | 0.849 | 0.887 | 4320 | 0.531 | 0.00244 | 0.724 | 0.389 | 0.00696 |
| 40 | 0.563 | 0.608 | 4400 | 0.991 | 0.00627 | 0.728 | 0.799 | 0.0119 |
| 60 | 0.502 | 0.518 | 4280 | 1.42 | 0.0163 | 0.734 | 1.19 | 0.0143 |
| 120 | 0.473 | 0.511 | 3610 | 1.95 | 0.114 | 0.735 | 2.72 | 0.0214 |
| 220 | 0.477 | 0.490 | 3500 | 1.69 | 0.152 | 0.728 | 4.56 | 0.0279 |
| 420 | 0.499 | 0.486 | 3530 | 1.39 | 0.201 | 0.724 | 7.16 | 0.0362 |
| 800 | 0.476 | 0.524 | 3490 | 0.869 | 0.265 | 0.706 | 10.6 | 0.0452 |
| 1450 | 0.395 | 0.415 | 3550 | 0.172 | 0.280 | 0.676 | 13.7 | 0.0513 |
| 2700 | 0.338 | 0.352 | 3560 | 0.102 | 0.296 | 0.648 | 16.3 | 0.0575 |
| 5000 | 0.273 | 0.288 | 3580 | 0.0646 | 0.280 | 0.620 | 16.9 | 0.0594 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 123 | 0.496 | 0.307 | 0.197 | 0.0792 | 0.123 | 2.42 | 1.96 |
| 1 | 87.2 | 0.444 | 0.296 | 0.260 | 0.0680 | 0.250 | 3.02 | 2.42 |
| 2 | 83.8 | 0.472 | 0.296 | 0.232 | 0.0719 | 0.264 | 3.24 | 2.60 |
| 3 | 78.5 | 0.545 | 0.254 | 0.201 | 0.0618 | 0.288 | 3.26 | 2.71 |
| 4 | 78.7 | 0.604 | 0.251 | 0.145 | 0.0616 | 0.319 | 3.23 | 2.78 |
| 5 | 88.5 | 0.604 | 0.254 | 0.142 | 0.0603 | 0.308 | 3.24 | 2.75 |
| 6 | 89.9 | 0.655 | 0.245 | 0.100 | 0.0512 | 0.326 | 3.38 | 2.83 |
| 7 | 77.3 | 0.642 | 0.232 | 0.126 | 0.0403 | 0.347 | 3.35 | 2.86 |
| 8 | 77.7 | 0.641 | 0.232 | 0.127 | 0.0352 | 0.373 | 3.42 | 2.86 |
| 9 | 81.9 | 0.628 | 0.213 | 0.159 | 0.0318 | 0.310 | 3.28 | 2.88 |
| 10 | 96.5 | 0.586 | 0.194 | 0.221 | 0.0324 | 0.245 | 3.20 | 2.94 |
| 11 | 93.5 | 0.644 | 0.198 | 0.157 | 0.0292 | 0.240 | 3.28 | 2.95 |
| 12 | 94.4 | 0.637 | 0.195 | 0.168 | 0.0267 | 0.247 | 3.31 | 2.97 |
| 13 | 91.3 | 0.646 | 0.195 | 0.158 | 0.0225 | 0.294 | 3.33 | 3.02 |
| 14 | 107 | 0.666 | 0.178 | 0.156 | 0.0238 | 0.280 | 3.31 | 3.07 |
| 15 | 115 | 0.633 | 0.164 | 0.203 | 0.0285 | 0.239 | 3.29 | 3.15 |
| 16 | 194 | 0.732 | 0.115 | 0.154 | 0.0281 | 0.184 | 3.19 | 3.25 |
| 17 | 141 | 0.718 | 0.104 | 0.177 | 0.0227 | 0.209 | 3.35 | 3.31 |
| 18 | 167 | 0.732 | 0.0930 | 0.175 | 0.0209 | 0.193 | 3.34 | 3.37 |
| 19 | 220 | 0.738 | 0.0702 | 0.192 | 0.0209 | 0.244 | 3.22 | 3.44 |
| 20 | 194 | 0.706 | 0.0585 | 0.236 | 0.0167 | 0.192 | 3.16 | 3.45 |
| 21 | 184 | 0.689 | 0.0418 | 0.269 | 0.0147 | 0.186 | 3.11 | 3.42 |
| 22 | 154 | 0.647 | 0.0369 | 0.316 | 0.0112 | 0.328 | 3.13 | 3.35 |
| 23 | 148 | 0.667 | 0.0344 | 0.298 | 0.00948 | 0.478 | 3.22 | 3.31 |
| 24 | 157 | 0.617 | 0.0268 | 0.356 | 0.00886 | 0.487 | 3.23 | 3.33 |
| 25 | 181 | 0.636 | 0.0283 | 0.336 | 0.00862 | 0.400 | 3.26 | 3.41 |
| 26 | 220 | 0.642 | 0.0256 | 0.332 | 0.0139 | 0.213 | 3.08 | 3.49 |
| 27 | 159 | 0.432 | 0.0114 | 0.557 | 0.0305 | 0.282 | 2.35 | 3.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
