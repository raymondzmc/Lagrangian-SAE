# Digest: il06-joint-cut-thr0.005-corr0.0003-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-thr0.005-corr0.0003-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- git commit: c8a2643a14
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the correction's rate is 0.0003 in place of 1e-4
- config diff from the parent:
  - trainable.correction_lr: 0.0001 -> 0.0003

## b. Hypothesis and predictions

**Hypothesis**

The kept form has used the correction's rate tuned for the baseline and the old joint arm (1e-4, the best of three for both at 128). This is its own grid, the same three values. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- 1e-4 stays the best of the three, as for the other two arms

## c. Health flags

- reached the count: no (active_count 3400 against K 3584, -5.1%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.99% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.360 against train_kl_window_mean 0.371 over the last 10% of steps (-3.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.369 | 0.334 [+10.4%] | - | 0.290 [+27.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.345 | 0.318 [+8.4%] | - | 0.274 [+25.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.349 | 0.318 [+9.8%] | - | 0.277 [+26.0%] |
| active_count, final step (neurons per token; nearer K is better) | 3400 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 100: spike: one training batch at 3.56 nats against a mean of 0.549 before it
- step 290: selection numbers at 90% of their final movement
- step 1750: output_share_from_bypass at 90% of its final value
- step 1750: spike: one training batch at 1.94 nats against a mean of 0.579 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.01 nats against a mean of 0.466 before it
- step 5000: best validation_kl on the probe batch: 0.349 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.204 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000256)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.01 | 1.09 | 4490 | 0.385 | 0.000818 | 0.708 | 0.392 | 0.00643 |
| 20 | 0.619 | 0.748 | 4550 | 0.671 | 0.00207 | 0.717 | 0.897 | 0.0128 |
| 40 | 0.494 | 0.551 | 4760 | 1.37 | 0.00613 | 0.701 | 1.88 | 0.0182 |
| 60 | 0.477 | 0.498 | 4590 | 1.97 | 0.0187 | 0.713 | 2.94 | 0.0214 |
| 120 | 0.905 | 0.920 | 4680 | 3.68 | 0.138 | 0.711 | 10.9 | 0.0546 |
| 220 | 0.709 | 0.702 | 3530 | 4.27 | 0.346 | 0.734 | 14.5 | 0.0599 |
| 420 | 0.720 | 0.701 | 3520 | 3.85 | 0.385 | 0.732 | 20.5 | 0.0709 |
| 800 | 0.625 | 0.682 | 3440 | 3.02 | 0.419 | 0.720 | 26.7 | 0.0815 |
| 1450 | 0.581 | 0.580 | 3480 | 1.53 | 0.430 | 0.709 | 33.8 | 0.0909 |
| 2700 | 0.520 | 0.510 | 3540 | 0.0193 | 0.423 | 0.693 | 41.8 | 0.102 |
| 5000 | 0.349 | 0.368 | 3400 | 0 | 0.396 | 0.669 | 43.7 | 0.105 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 105 | 0.341 | 0.523 | 0.136 | 0.180 | 0.180 | 7.84 | 5.80 |
| 1 | 89.1 | 0.380 | 0.462 | 0.158 | 0.291 | 0.393 | 8.31 | 6.08 |
| 2 | 84.4 | 0.407 | 0.441 | 0.152 | 0.244 | 0.418 | 8.48 | 6.17 |
| 3 | 78.4 | 0.487 | 0.377 | 0.136 | 0.181 | 0.424 | 8.46 | 6.25 |
| 4 | 82.1 | 0.557 | 0.339 | 0.103 | 0.203 | 0.454 | 8.35 | 6.40 |
| 5 | 92.7 | 0.539 | 0.350 | 0.111 | 0.188 | 0.456 | 8.48 | 6.37 |
| 6 | 95.1 | 0.580 | 0.341 | 0.0792 | 0.162 | 0.466 | 8.84 | 6.50 |
| 7 | 84.9 | 0.574 | 0.322 | 0.104 | 0.134 | 0.474 | 8.83 | 6.55 |
| 8 | 87.5 | 0.573 | 0.323 | 0.103 | 0.149 | 0.487 | 8.85 | 6.56 |
| 9 | 92.5 | 0.569 | 0.301 | 0.130 | 0.129 | 0.433 | 8.35 | 6.61 |
| 10 | 97.7 | 0.535 | 0.284 | 0.181 | 0.122 | 0.376 | 8.25 | 6.83 |
| 11 | 101 | 0.585 | 0.285 | 0.130 | 0.0884 | 0.387 | 8.43 | 6.93 |
| 12 | 102 | 0.579 | 0.284 | 0.136 | 0.0898 | 0.399 | 8.47 | 6.98 |
| 13 | 102 | 0.585 | 0.282 | 0.133 | 0.0986 | 0.443 | 8.43 | 7.10 |
| 14 | 116 | 0.608 | 0.263 | 0.129 | 0.0929 | 0.436 | 8.39 | 7.21 |
| 15 | 117 | 0.580 | 0.244 | 0.176 | 0.103 | 0.379 | 8.28 | 7.49 |
| 16 | 140 | 0.661 | 0.190 | 0.149 | 0.0827 | 0.240 | 7.96 | 7.78 |
| 17 | 132 | 0.690 | 0.157 | 0.153 | 0.0547 | 0.342 | 8.19 | 7.94 |
| 18 | 141 | 0.698 | 0.147 | 0.155 | 0.0428 | 0.296 | 8.30 | 8.27 |
| 19 | 162 | 0.709 | 0.119 | 0.172 | 0.0468 | 0.225 | 8.16 | 8.59 |
| 20 | 156 | 0.693 | 0.0991 | 0.207 | 0.0369 | 0.255 | 8.05 | 8.63 |
| 21 | 154 | 0.678 | 0.0713 | 0.250 | 0.0331 | 0.278 | 7.85 | 8.61 |
| 22 | 150 | 0.643 | 0.0670 | 0.290 | 0.0250 | 0.459 | 8.09 | 8.47 |
| 23 | 150 | 0.651 | 0.0659 | 0.283 | 0.0222 | 0.558 | 8.27 | 8.47 |
| 24 | 159 | 0.603 | 0.0554 | 0.342 | 0.0216 | 0.570 | 8.28 | 8.68 |
| 25 | 175 | 0.618 | 0.0599 | 0.322 | 0.0209 | 0.520 | 8.33 | 9.03 |
| 26 | 197 | 0.599 | 0.0592 | 0.342 | 0.0551 | 0.348 | 7.88 | 9.36 |
| 27 | 156 | 0.402 | 0.0322 | 0.566 | 0.275 | 0.386 | 6.67 | 9.06 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
- layers whose output is more than half bypass: [0]
