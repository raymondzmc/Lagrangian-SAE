# Digest: il06-scaled-split-cont-lr0.003-K1792-s42

## a. Header

- run: il06-scaled-split-cont-lr0.003-K1792-s42
- parent: il06-split-cont-lr0.01-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: a trained scale per neuron inside each layer's ranking as well (scales and shifts at rate 0.003), from the same start
- config diff from the parent:
  - optim.lr: 0.01 -> 0.003
  - trainable.mask.learn_scale: False -> True

## b. Hypothesis and predictions

**Hypothesis**

Candidate D1 of Amendment 1 as worded: rank inside each layer by a learned scale times the magnitude, scales from 1, from the trained baseline, the multiplier kept so the split is learned. Round 2's scale inside a fixed-count top-k did harm at rates 0.01 and above and nothing at 0.003.

**Predictions**

- at step 0 identical to the continued baseline
- D1 adds to D2: at least 4.3% below il06-split-cont-lr0.01-K1792-s42
- the scales do harm again: above it, with the share inside own-count top-k falling under 0.9
- the lower rate is the safer one

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.69% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.361 against train_kl_window_mean 0.371 over the last 10% of steps (-2.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.376 | 0.400 [-5.8%] | - | 0.430 [-12.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.359 | 0.385 [-6.9%] | - | 0.422 [-15.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.359 | 0.385 [-6.9%] | - | 0.422 [-15.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58834972 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 0: re-mixing matrix at 90% of its final change
- step 0: bypass matrix at 90% of its final norm
- step 0: output_share_from_bypass at 90% of its final value
- step 3850: selection numbers at 90% of their final movement
- step 4900: multiplier within 1% of its final value (0.145) from here on
- step 4950: best validation_kl on the probe batch: 0.358 nats
- step 5000: kept set never stops changing (final rate 0.263 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000103)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.422 | - | 1790 | - | 0 | 1.00 | 18.4 | 0.0701 |
| 10 | 0.418 | 0.415 | 1790 | 0.0694 | 0.00916 | 0.979 | 18.4 | 0.0702 |
| 20 | 0.424 | 0.419 | 1790 | 0.106 | 0.0126 | 0.972 | 18.4 | 0.0702 |
| 40 | 0.420 | 0.413 | 1790 | 0.0897 | 0.0170 | 0.958 | 18.4 | 0.0699 |
| 60 | 0.419 | 0.415 | 1790 | 0.0987 | 0.0203 | 0.941 | 18.4 | 0.0701 |
| 120 | 0.414 | 0.402 | 1790 | 0.102 | 0.0277 | 0.871 | 18.4 | 0.0697 |
| 220 | 0.409 | 0.409 | 1790 | 0.115 | 0.0368 | 0.765 | 18.4 | 0.0695 |
| 420 | 0.398 | 0.412 | 1790 | 0.139 | 0.0506 | 0.663 | 18.5 | 0.0689 |
| 800 | 0.391 | 0.403 | 1790 | 0.151 | 0.0709 | 0.612 | 18.5 | 0.0689 |
| 1450 | 0.382 | 0.392 | 1790 | 0.156 | 0.0974 | 0.587 | 18.5 | 0.0688 |
| 2700 | 0.371 | 0.375 | 1790 | 0.148 | 0.133 | 0.559 | 18.6 | 0.0693 |
| 5000 | 0.359 | 0.380 | 1790 | 0.145 | 0.172 | 0.533 | 18.8 | 0.0697 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 37.0 | 0.449 | 0.346 | 0.206 | 0.101 | 0.151 | 2.64 | 2.07 |
| 1 | 20.0 | 0.398 | 0.316 | 0.286 | 0.102 | 0.145 | 2.97 | 2.32 |
| 2 | 25.0 | 0.422 | 0.323 | 0.255 | 0.0891 | 0.139 | 3.21 | 2.59 |
| 3 | 24.0 | 0.504 | 0.273 | 0.222 | 0.0791 | 0.145 | 3.30 | 2.71 |
| 4 | 26.0 | 0.570 | 0.269 | 0.161 | 0.0687 | 0.148 | 3.36 | 2.74 |
| 5 | 33.0 | 0.567 | 0.272 | 0.161 | 0.0613 | 0.137 | 3.36 | 2.69 |
| 6 | 36.0 | 0.620 | 0.267 | 0.114 | 0.0591 | 0.139 | 3.51 | 2.76 |
| 7 | 32.0 | 0.610 | 0.250 | 0.140 | 0.0430 | 0.141 | 3.45 | 2.79 |
| 8 | 34.0 | 0.607 | 0.251 | 0.142 | 0.0383 | 0.146 | 3.56 | 2.78 |
| 9 | 37.0 | 0.591 | 0.231 | 0.178 | 0.0345 | 0.153 | 3.38 | 2.82 |
| 10 | 41.0 | 0.538 | 0.212 | 0.250 | 0.0338 | 0.159 | 3.28 | 2.91 |
| 11 | 36.0 | 0.575 | 0.237 | 0.188 | 0.0324 | 0.163 | 3.37 | 2.97 |
| 12 | 35.0 | 0.570 | 0.232 | 0.198 | 0.0291 | 0.164 | 3.41 | 3.01 |
| 13 | 32.0 | 0.579 | 0.233 | 0.189 | 0.0249 | 0.164 | 3.47 | 3.11 |
| 14 | 40.0 | 0.599 | 0.217 | 0.185 | 0.0264 | 0.167 | 3.47 | 3.19 |
| 15 | 45.0 | 0.572 | 0.194 | 0.234 | 0.0314 | 0.177 | 3.46 | 3.34 |
| 16 | 82.0 | 0.668 | 0.146 | 0.186 | 0.0358 | 0.174 | 3.44 | 3.56 |
| 17 | 67.0 | 0.681 | 0.118 | 0.200 | 0.0263 | 0.182 | 3.77 | 3.63 |
| 18 | 88.0 | 0.687 | 0.111 | 0.202 | 0.0256 | 0.186 | 3.77 | 3.80 |
| 19 | 107 | 0.690 | 0.0869 | 0.223 | 0.0286 | 0.206 | 3.66 | 4.02 |
| 20 | 104 | 0.658 | 0.0742 | 0.268 | 0.0248 | 0.191 | 3.79 | 4.14 |
| 21 | 106 | 0.646 | 0.0548 | 0.299 | 0.0210 | 0.193 | 3.82 | 4.24 |
| 22 | 92.0 | 0.607 | 0.0485 | 0.344 | 0.0179 | 0.180 | 3.97 | 4.24 |
| 23 | 91.0 | 0.629 | 0.0461 | 0.325 | 0.0177 | 0.182 | 4.17 | 4.26 |
| 24 | 104 | 0.573 | 0.0361 | 0.391 | 0.0173 | 0.197 | 4.20 | 4.37 |
| 25 | 128 | 0.586 | 0.0381 | 0.376 | 0.0207 | 0.212 | 4.27 | 4.59 |
| 26 | 166 | 0.606 | 0.0339 | 0.360 | 0.0237 | 0.238 | 4.04 | 4.81 |
| 27 | 124 | 0.408 | 0.0148 | 0.577 | 0.0357 | 0.251 | 2.96 | 4.61 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
