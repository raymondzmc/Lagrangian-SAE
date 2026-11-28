# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K7168-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K7168-s42
- git commit: 97a6a97c02
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the kernel's width is 0.5 in place of 0.2
- config diff from the parent:
  - trainable.mask.bandwidth: 0.2 -> 0.5

## b. Hypothesis and predictions

**Hypothesis**

The same setting at 256 a layer, where done asks for not worse on average.

**Predictions**

- not worse than the kept form at this count (0.2260) by more than 1%

## c. Health flags

- reached the count: yes (active_count 7138 against K 7168, -0.4%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.88% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.217 against train_kl_window_mean 0.225 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.227 | 0.261 [-13.1%] | - | 0.226 [+0.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.216 | 0.247 [-12.4%] | - | 0.208 [+3.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.215 | 0.247 [-12.9%] | - | 0.207 [+3.5%] |
| active_count, final step (neurons per token; nearer K is better) | 7138 | 7168 | - | 7100 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 330: spike: one training batch at 1.24 nats against a mean of 0.400 before it
- step 750: selection numbers at 90% of their final movement
- step 1350: spike: one training batch at 1.10 nats against a mean of 0.347 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 1850: re-mixing matrix at 90% of its final change
- step 1850: bypass matrix at 90% of its final norm
- step 1900: spike: one training batch at 1.09 nats against a mean of 0.363 before it
- step 2700: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.214 nats
- step 5000: multiplier within 1% of its final value (0.0729) from here on
- step 5000: kept set never stops changing (final rate 0.176 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.749 | - | 7130 | - | 0 | 0.799 | 0 | 0 |
| 10 | 0.532 | 0.662 | 7660 | 0.164 | 0.000955 | 0.796 | 0.148 | 0.00276 |
| 20 | 0.442 | 0.537 | 7730 | 0.285 | 0.00236 | 0.795 | 0.341 | 0.00554 |
| 40 | 0.372 | 0.398 | 7930 | 0.494 | 0.00582 | 0.793 | 0.743 | 0.00950 |
| 60 | 0.344 | 0.351 | 7870 | 0.719 | 0.0123 | 0.793 | 1.17 | 0.0119 |
| 120 | 0.344 | 0.370 | 7310 | 1.08 | 0.0833 | 0.797 | 2.87 | 0.0191 |
| 220 | 0.357 | 0.369 | 7050 | 0.984 | 0.141 | 0.789 | 4.93 | 0.0260 |
| 420 | 0.396 | 0.393 | 7050 | 0.881 | 0.211 | 0.781 | 8.01 | 0.0360 |
| 800 | 0.346 | 0.392 | 6990 | 0.489 | 0.248 | 0.762 | 10.9 | 0.0428 |
| 1450 | 0.339 | 0.360 | 7060 | 0.217 | 0.273 | 0.743 | 14.0 | 0.0503 |
| 2700 | 0.284 | 0.291 | 7100 | 0.114 | 0.281 | 0.723 | 16.4 | 0.0561 |
| 5000 | 0.215 | 0.225 | 7140 | 0.0729 | 0.263 | 0.705 | 16.8 | 0.0568 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 292 | 0.503 | 0.311 | 0.186 | 0.0754 | 0.129 | 2.77 | 2.22 |
| 1 | 229 | 0.476 | 0.285 | 0.239 | 0.0674 | 0.173 | 3.22 | 2.50 |
| 2 | 235 | 0.510 | 0.276 | 0.215 | 0.0630 | 0.156 | 3.32 | 2.61 |
| 3 | 236 | 0.569 | 0.244 | 0.187 | 0.0525 | 0.166 | 3.32 | 2.70 |
| 4 | 239 | 0.620 | 0.245 | 0.135 | 0.0565 | 0.168 | 3.25 | 2.79 |
| 5 | 247 | 0.627 | 0.244 | 0.129 | 0.0509 | 0.174 | 3.27 | 2.76 |
| 6 | 237 | 0.672 | 0.234 | 0.0939 | 0.0432 | 0.198 | 3.44 | 2.86 |
| 7 | 202 | 0.662 | 0.221 | 0.116 | 0.0320 | 0.225 | 3.41 | 2.90 |
| 8 | 186 | 0.657 | 0.224 | 0.119 | 0.0295 | 0.281 | 3.45 | 2.90 |
| 9 | 197 | 0.648 | 0.207 | 0.145 | 0.0259 | 0.273 | 3.36 | 2.93 |
| 10 | 226 | 0.615 | 0.185 | 0.200 | 0.0285 | 0.251 | 3.25 | 2.95 |
| 11 | 240 | 0.679 | 0.180 | 0.141 | 0.0211 | 0.246 | 3.29 | 2.93 |
| 12 | 249 | 0.673 | 0.175 | 0.151 | 0.0206 | 0.242 | 3.31 | 2.94 |
| 13 | 232 | 0.678 | 0.180 | 0.142 | 0.0168 | 0.308 | 3.31 | 2.97 |
| 14 | 247 | 0.691 | 0.165 | 0.144 | 0.0185 | 0.301 | 3.28 | 3.01 |
| 15 | 261 | 0.664 | 0.146 | 0.189 | 0.0204 | 0.255 | 3.22 | 3.07 |
| 16 | 344 | 0.748 | 0.105 | 0.146 | 0.0206 | 0.173 | 3.09 | 3.15 |
| 17 | 268 | 0.733 | 0.0981 | 0.169 | 0.0168 | 0.233 | 3.24 | 3.22 |
| 18 | 292 | 0.745 | 0.0865 | 0.168 | 0.0145 | 0.204 | 3.20 | 3.23 |
| 19 | 350 | 0.751 | 0.0644 | 0.184 | 0.0148 | 0.198 | 3.05 | 3.28 |
| 20 | 310 | 0.719 | 0.0528 | 0.228 | 0.0115 | 0.182 | 2.97 | 3.28 |
| 21 | 289 | 0.696 | 0.0373 | 0.266 | 0.0100 | 0.213 | 2.91 | 3.23 |
| 22 | 243 | 0.655 | 0.0331 | 0.312 | 0.00767 | 0.416 | 2.97 | 3.16 |
| 23 | 223 | 0.672 | 0.0313 | 0.297 | 0.00712 | 0.535 | 3.08 | 3.14 |
| 24 | 237 | 0.623 | 0.0244 | 0.353 | 0.00654 | 0.536 | 3.10 | 3.16 |
| 25 | 269 | 0.648 | 0.0260 | 0.326 | 0.00599 | 0.436 | 3.10 | 3.23 |
| 26 | 324 | 0.652 | 0.0249 | 0.323 | 0.0113 | 0.216 | 2.92 | 3.31 |
| 27 | 235 | 0.424 | 0.0106 | 0.566 | 0.0314 | 0.468 | 2.31 | 3.18 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
