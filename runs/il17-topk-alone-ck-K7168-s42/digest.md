# Digest: il17-topk-alone-ck-K7168-s42

## a. Header

- run: il17-topk-alone-ck-K7168-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
- change from the parent: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
- config diff from the parent:
  - log.validate_at: [0.9, 1.0] -> []
  - optim.clip: (absent) -> torch
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - optim.train_contexts: 20000 -> 0
  - trainable.correction: recon_skip -> None
  - trainable.loss: (absent) -> kl
  - ... and 3 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- far above every trained arm; a reference row

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.31 | 0.295 [+343.6%] | - | 0.258 [+407.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.17 | 0.273 [+329.5%] | - | 0.248 [+372.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 1.17 | 0.273 [+329.5%] | - | 0.249 [+371.8%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7043 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 1.17 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 1.17 | 7170 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 256 | 0.720 | 0 | 0.280 | 0.0802 |
| 1 | 256 | 0.526 | 0 | 0.474 | 0.0434 |
| 2 | 256 | 0.673 | 0 | 0.327 | 0.0407 |
| 3 | 256 | 0.543 | 0 | 0.457 | 0.0451 |
| 4 | 256 | 0.699 | 0 | 0.301 | 0.0500 |
| 5 | 256 | 0.782 | 0 | 0.218 | 0.0482 |
| 6 | 256 | 0.808 | 0 | 0.192 | 0.0402 |
| 7 | 256 | 0.799 | 0 | 0.201 | 0.0364 |
| 8 | 256 | 0.813 | 0 | 0.187 | 0.0303 |
| 9 | 256 | 0.761 | 0 | 0.239 | 0.0243 |
| 10 | 256 | 0.627 | 0 | 0.373 | 0.0274 |
| 11 | 256 | 0.792 | 0 | 0.208 | 0.0194 |
| 12 | 256 | 0.816 | 0 | 0.184 | 0.0186 |
| 13 | 256 | 0.813 | 0 | 0.187 | 0.0134 |
| 14 | 256 | 0.832 | 0 | 0.168 | 0.0129 |
| 15 | 256 | 0.778 | 0 | 0.222 | 0.0146 |
| 16 | 256 | 0.820 | 0 | 0.180 | 0.0213 |
| 17 | 256 | 0.718 | 0 | 0.282 | 0.0128 |
| 18 | 256 | 0.727 | 0 | 0.273 | 0.0120 |
| 19 | 256 | 0.724 | 0 | 0.276 | 0.0150 |
| 20 | 256 | 0.638 | 0 | 0.362 | 0.00929 |
| 21 | 256 | 0.629 | 0 | 0.371 | 0.00596 |
| 22 | 256 | 0.554 | 0 | 0.446 | 0.00413 |
| 23 | 256 | 0.535 | 0 | 0.465 | 0.00411 |
| 24 | 256 | 0.441 | 0 | 0.559 | 0.00595 |
| 25 | 256 | 0.446 | 0 | 0.554 | 0.0109 |
| 26 | 256 | 0.347 | 0 | 0.653 | 0.0124 |
| 27 | 256 | 0.333 | 0 | 0.667 | 0.00710 |

## h. Anomalies

- the probe took 3.13 of 3.17 seconds, over the 10% allowed
