# Digest: il06-joint-cut-thr0.01-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-thr0.01-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' rate is 0.01 in place of 0.005 (the count's control unchanged)
- config diff from the parent:
  - optim.lr: 0.005 -> 0.01

## b. Hypothesis and predictions

**Hypothesis**

The thresholds' rate grid at 128 a layer (0.0025, 0.005, 0.01), the same size as the baseline's grid for its rate; at 64 a layer 0.01 was 2.7% worse than 0.005. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- within 3% of the kept form
- 0.005 stays the best of the three

## c. Health flags

- reached the count: yes (active_count 3563 against K 3584, -0.6%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.76% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.282 against train_kl_window_mean 0.286 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.288 | 0.334 [-13.8%] | - | 0.290 [-0.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.280 | 0.318 [-12.1%] | - | 0.274 [+2.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.281 | 0.318 [-11.6%] | - | 0.277 [+1.5%] |
| active_count, final step (neurons per token; nearer K is better) | 3563 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: spike: one training batch at 1.63 nats against a mean of 0.504 before it
- step 1100: selection numbers at 90% of their final movement
- step 1600: spike: one training batch at 1.03 nats against a mean of 0.402 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 2550: spike: one training batch at 1.18 nats against a mean of 0.366 before it
- step 4650: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.280 nats
- step 5000: multiplier within 1% of its final value (0.0751) from here on
- step 5000: kept set never stops changing (final rate 0.201 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.44 | 1.21 | 4270 | 0.270 | 0.00176 | 0.724 | 0.163 | 0.00318 |
| 20 | 0.833 | 0.883 | 4310 | 0.527 | 0.00450 | 0.726 | 0.388 | 0.00694 |
| 40 | 0.554 | 0.606 | 4380 | 0.973 | 0.0113 | 0.728 | 0.797 | 0.0119 |
| 60 | 0.500 | 0.519 | 4210 | 1.36 | 0.0249 | 0.737 | 1.19 | 0.0143 |
| 120 | 0.518 | 0.571 | 3630 | 1.67 | 0.131 | 0.729 | 2.81 | 0.0223 |
| 220 | 0.492 | 0.500 | 3450 | 1.42 | 0.181 | 0.711 | 4.82 | 0.0293 |
| 420 | 0.556 | 0.504 | 3520 | 1.11 | 0.219 | 0.700 | 7.18 | 0.0366 |
| 800 | 0.424 | 0.507 | 3500 | 0.581 | 0.291 | 0.672 | 10.6 | 0.0451 |
| 1450 | 0.394 | 0.409 | 3540 | 0.199 | 0.332 | 0.640 | 13.5 | 0.0511 |
| 2700 | 0.353 | 0.360 | 3540 | 0.128 | 0.360 | 0.613 | 16.2 | 0.0577 |
| 5000 | 0.281 | 0.288 | 3560 | 0.0751 | 0.347 | 0.585 | 16.8 | 0.0594 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 126 | 0.504 | 0.295 | 0.201 | 0.0765 | 0.190 | 2.10 | 1.78 |
| 1 | 86.7 | 0.445 | 0.292 | 0.263 | 0.0722 | 0.316 | 2.92 | 2.34 |
| 2 | 81.4 | 0.467 | 0.299 | 0.234 | 0.0725 | 0.334 | 3.22 | 2.60 |
| 3 | 73.2 | 0.540 | 0.255 | 0.204 | 0.0638 | 0.363 | 3.24 | 2.69 |
| 4 | 73.7 | 0.601 | 0.253 | 0.146 | 0.0617 | 0.389 | 3.21 | 2.75 |
| 5 | 83.4 | 0.601 | 0.256 | 0.143 | 0.0607 | 0.379 | 3.21 | 2.72 |
| 6 | 86.5 | 0.652 | 0.247 | 0.101 | 0.0530 | 0.385 | 3.37 | 2.81 |
| 7 | 73.5 | 0.637 | 0.235 | 0.128 | 0.0403 | 0.422 | 3.34 | 2.84 |
| 8 | 73.3 | 0.637 | 0.234 | 0.129 | 0.0357 | 0.444 | 3.41 | 2.84 |
| 9 | 78.5 | 0.626 | 0.215 | 0.159 | 0.0327 | 0.384 | 3.26 | 2.88 |
| 10 | 95.1 | 0.584 | 0.194 | 0.221 | 0.0328 | 0.313 | 3.19 | 2.93 |
| 11 | 92.8 | 0.641 | 0.201 | 0.158 | 0.0287 | 0.309 | 3.27 | 2.95 |
| 12 | 95.7 | 0.637 | 0.196 | 0.167 | 0.0270 | 0.319 | 3.30 | 2.97 |
| 13 | 88.5 | 0.644 | 0.197 | 0.159 | 0.0229 | 0.361 | 3.32 | 3.03 |
| 14 | 104 | 0.662 | 0.181 | 0.157 | 0.0239 | 0.347 | 3.30 | 3.07 |
| 15 | 114 | 0.630 | 0.166 | 0.204 | 0.0288 | 0.306 | 3.27 | 3.15 |
| 16 | 205 | 0.734 | 0.114 | 0.152 | 0.0275 | 0.249 | 3.18 | 3.25 |
| 17 | 141 | 0.719 | 0.104 | 0.177 | 0.0234 | 0.278 | 3.33 | 3.29 |
| 18 | 173 | 0.731 | 0.0942 | 0.175 | 0.0206 | 0.253 | 3.32 | 3.38 |
| 19 | 231 | 0.738 | 0.0706 | 0.191 | 0.0207 | 0.298 | 3.23 | 3.45 |
| 20 | 200 | 0.706 | 0.0586 | 0.235 | 0.0168 | 0.250 | 3.16 | 3.46 |
| 21 | 187 | 0.688 | 0.0416 | 0.270 | 0.0146 | 0.251 | 3.10 | 3.44 |
| 22 | 151 | 0.647 | 0.0376 | 0.316 | 0.0117 | 0.398 | 3.14 | 3.37 |
| 23 | 141 | 0.665 | 0.0346 | 0.300 | 0.00993 | 0.550 | 3.24 | 3.34 |
| 24 | 150 | 0.614 | 0.0270 | 0.359 | 0.00932 | 0.557 | 3.25 | 3.36 |
| 25 | 175 | 0.635 | 0.0283 | 0.337 | 0.00905 | 0.464 | 3.27 | 3.44 |
| 26 | 224 | 0.642 | 0.0254 | 0.333 | 0.0139 | 0.268 | 3.10 | 3.52 |
| 27 | 158 | 0.431 | 0.0114 | 0.557 | 0.0325 | 0.349 | 2.36 | 3.40 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
