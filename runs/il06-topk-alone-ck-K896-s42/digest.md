# Digest: il06-topk-alone-ck-K896-s42

## a. Header

- run: il06-topk-alone-ck-K896-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 0b856efe65
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
- change from the parent: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
- config diff from the parent:
  - data.train_more: [43000, 300000] -> None
  - log.every_steps: 1 -> 20
  - log.validate_at: [0.9, 1.0] -> []
  - optim.fused: (absent) -> False
  - optim.lr: 0.0001 -> 0.01
  - optim.matrix_optimizer: (absent) -> adam
  - optim.train_contexts: 40000 -> 0
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

A reference row of the published-baselines table, not a new arm: top-k alone was run at 64 and 128 a layer and never scored on the benchmarks.

**Predictions**

- at 64 and 128 a layer the test KL is the reported run's (2.6327 and 1.4917) to three decimals
- benchmark accuracy near chance at 32 a layer

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 3.86 | 0.548 [+603.7%] | - | 0.459 [+741.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 3.98 | 0.529 [+652.8%] | - | 0.447 [+792.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 3.98 | 0.529 [+652.8%] | - | 0.447 [+792.3%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 894.5 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 3.98 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 3.98 | 896 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 32.0 | 0.680 | 0 | 0.320 | 0.901 |
| 1 | 32.0 | 0.528 | 0 | 0.472 | 0.0869 |
| 2 | 32.0 | 0.644 | 0 | 0.356 | 0.0874 |
| 3 | 32.0 | 0.619 | 0 | 0.381 | 0.0901 |
| 4 | 32.0 | 0.696 | 0 | 0.304 | 0.0726 |
| 5 | 32.0 | 0.731 | 0 | 0.269 | 0.0706 |
| 6 | 32.0 | 0.797 | 0 | 0.203 | 0.0645 |
| 7 | 32.0 | 0.776 | 0 | 0.224 | 0.0483 |
| 8 | 32.0 | 0.789 | 0 | 0.211 | 0.0387 |
| 9 | 32.0 | 0.741 | 0 | 0.259 | 0.0361 |
| 10 | 32.0 | 0.648 | 0 | 0.352 | 0.0383 |
| 11 | 32.0 | 0.747 | 0 | 0.253 | 0.0333 |
| 12 | 32.0 | 0.739 | 0 | 0.261 | 0.0297 |
| 13 | 32.0 | 0.739 | 0 | 0.261 | 0.0254 |
| 14 | 32.0 | 0.741 | 0 | 0.259 | 0.0265 |
| 15 | 32.0 | 0.673 | 0 | 0.327 | 0.0311 |
| 16 | 32.0 | 0.722 | 0 | 0.278 | 0.0604 |
| 17 | 32.0 | 0.650 | 0 | 0.350 | 0.0347 |
| 18 | 32.0 | 0.667 | 0 | 0.333 | 0.0396 |
| 19 | 32.0 | 0.615 | 0 | 0.385 | 0.0624 |
| 20 | 32.0 | 0.540 | 0 | 0.460 | 0.0523 |
| 21 | 32.0 | 0.494 | 0 | 0.506 | 0.0426 |
| 22 | 32.0 | 0.408 | 0 | 0.592 | 0.0326 |
| 23 | 32.0 | 0.394 | 0 | 0.606 | 0.0341 |
| 24 | 32.0 | 0.325 | 0 | 0.675 | 0.0327 |
| 25 | 32.0 | 0.360 | 0 | 0.640 | 0.0451 |
| 26 | 32.0 | 0.355 | 0 | 0.645 | 0.0669 |
| 27 | 32.0 | 0.236 | 0 | 0.764 | 0.0660 |

## h. Anomalies

- layer 0 alone costs 0.901 nats, 20.0 times the median layer
- the probe took 3.44 of 3.62 seconds, over the 10% allowed
