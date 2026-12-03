# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K7168-s0

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K7168-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s0
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: none: an exact repeat, run so that its trained weights are kept for the behaviour measures (the first run was collected without them)
- config diff from the parent:
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the trained correction draws no random numbers once the data order is fixed, so the repeat is the first run on another GPU.

**Predictions**

- test KL reproduces the first run's 0.25146233604281554 to every stored digit, as the 33 repeats of 30 Nov did

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.53% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.249 against train_kl_window_mean 0.256 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.254 | 0.254 [+0.0%] | - | 0.254 [+0.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.246 | 0.246 [+0.0%] | - | 0.246 [+0.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.246 | 0.246 [+0.0%] | - | 0.246 [+0.0%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7168 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 400: spike: one training batch at 1.40 nats against a mean of 0.453 before it
- step 1500: output_share_from_bypass at 90% of its final value
- step 1500: spike: one training batch at 1.45 nats against a mean of 0.383 before it
- step 1850: bypass matrix at 90% of its final norm
- step 1900: re-mixing matrix at 90% of its final change
- step 2100: spike: one training batch at 0.962 nats against a mean of 0.334 before it
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.246 nats
- step 5000: kept set never stops changing (final rate 0.172 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.803 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.624 | 0.722 | 7170 | 1.00 | 0.146 | 0.00278 |
| 20 | 0.518 | 0.582 | 7170 | 1.00 | 0.342 | 0.00570 |
| 40 | 0.416 | 0.448 | 7170 | 1.00 | 0.757 | 0.0101 |
| 60 | 0.392 | 0.410 | 7170 | 1.00 | 1.20 | 0.0126 |
| 120 | 0.390 | 0.427 | 7170 | 1.00 | 2.99 | 0.0197 |
| 220 | 0.390 | 0.398 | 7170 | 1.00 | 5.01 | 0.0263 |
| 420 | 0.429 | 0.407 | 7170 | 1.00 | 7.81 | 0.0350 |
| 800 | 0.419 | 0.394 | 7170 | 1.00 | 11.1 | 0.0433 |
| 1450 | 0.398 | 0.383 | 7170 | 1.00 | 14.2 | 0.0511 |
| 2700 | 0.309 | 0.318 | 7170 | 1.00 | 16.9 | 0.0577 |
| 5000 | 0.246 | 0.247 | 7170 | 1.00 | 17.3 | 0.0586 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.466 | 0.360 | 0.174 | 0.0892 | 3.47 | 2.69 |
| 1 | 256 | 0.474 | 0.296 | 0.231 | 0.0602 | 3.31 | 2.60 |
| 2 | 256 | 0.524 | 0.281 | 0.196 | 0.0669 | 3.36 | 2.66 |
| 3 | 256 | 0.572 | 0.246 | 0.182 | 0.0597 | 3.36 | 2.78 |
| 4 | 256 | 0.619 | 0.250 | 0.131 | 0.0589 | 3.30 | 2.87 |
| 5 | 256 | 0.627 | 0.246 | 0.127 | 0.0477 | 3.32 | 2.84 |
| 6 | 256 | 0.671 | 0.238 | 0.0916 | 0.0402 | 3.44 | 2.93 |
| 7 | 256 | 0.663 | 0.224 | 0.113 | 0.0292 | 3.45 | 2.95 |
| 8 | 256 | 0.662 | 0.223 | 0.115 | 0.0259 | 3.48 | 2.95 |
| 9 | 256 | 0.656 | 0.204 | 0.141 | 0.0230 | 3.38 | 2.97 |
| 10 | 256 | 0.618 | 0.187 | 0.195 | 0.0272 | 3.26 | 2.98 |
| 11 | 256 | 0.681 | 0.180 | 0.138 | 0.0189 | 3.32 | 2.97 |
| 12 | 256 | 0.674 | 0.177 | 0.149 | 0.0178 | 3.34 | 2.98 |
| 13 | 256 | 0.680 | 0.181 | 0.139 | 0.0148 | 3.36 | 3.01 |
| 14 | 256 | 0.691 | 0.167 | 0.142 | 0.0164 | 3.33 | 3.06 |
| 15 | 256 | 0.667 | 0.148 | 0.185 | 0.0196 | 3.31 | 3.14 |
| 16 | 256 | 0.742 | 0.111 | 0.147 | 0.0207 | 3.15 | 3.23 |
| 17 | 256 | 0.730 | 0.0997 | 0.171 | 0.0156 | 3.30 | 3.27 |
| 18 | 256 | 0.741 | 0.0891 | 0.170 | 0.0141 | 3.29 | 3.28 |
| 19 | 256 | 0.741 | 0.0674 | 0.191 | 0.0166 | 3.17 | 3.36 |
| 20 | 256 | 0.710 | 0.0558 | 0.234 | 0.0126 | 3.11 | 3.38 |
| 21 | 256 | 0.691 | 0.0386 | 0.270 | 0.0108 | 3.06 | 3.34 |
| 22 | 256 | 0.648 | 0.0345 | 0.317 | 0.00789 | 3.16 | 3.29 |
| 23 | 256 | 0.666 | 0.0321 | 0.302 | 0.00909 | 3.27 | 3.28 |
| 24 | 256 | 0.613 | 0.0254 | 0.362 | 0.00824 | 3.31 | 3.32 |
| 25 | 256 | 0.641 | 0.0273 | 0.332 | 0.00958 | 3.35 | 3.41 |
| 26 | 256 | 0.642 | 0.0260 | 0.332 | 0.0170 | 3.17 | 3.51 |
| 27 | 256 | 0.427 | 0.0115 | 0.561 | 0.0343 | 2.49 | 3.34 |

## h. Anomalies

- none flagged
