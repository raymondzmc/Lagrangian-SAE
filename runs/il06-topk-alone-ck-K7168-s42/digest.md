# Digest: il06-topk-alone-ck-K7168-s42

## a. Header

- run: il06-topk-alone-ck-K7168-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: 0b856efe65
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.803 | 0.261 [+207.3%] | - | 0.227 [+253.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.772 | 0.247 [+213.2%] | - | 0.216 [+257.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.772 | 0.247 [+213.2%] | - | 0.215 [+259.7%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7138 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 0.772 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 0.772 | 7170 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 256 | 0.721 | 0 | 0.279 | 0.0768 |
| 1 | 256 | 0.600 | 0 | 0.400 | 0.0422 |
| 2 | 256 | 0.670 | 0 | 0.330 | 0.0525 |
| 3 | 256 | 0.677 | 0 | 0.323 | 0.0494 |
| 4 | 256 | 0.751 | 0 | 0.249 | 0.0455 |
| 5 | 256 | 0.784 | 0 | 0.216 | 0.0356 |
| 6 | 256 | 0.839 | 0 | 0.161 | 0.0333 |
| 7 | 256 | 0.819 | 0 | 0.181 | 0.0253 |
| 8 | 256 | 0.820 | 0 | 0.180 | 0.0193 |
| 9 | 256 | 0.780 | 0 | 0.220 | 0.0168 |
| 10 | 256 | 0.705 | 0 | 0.295 | 0.0182 |
| 11 | 256 | 0.801 | 0 | 0.199 | 0.0145 |
| 12 | 256 | 0.789 | 0 | 0.211 | 0.0132 |
| 13 | 256 | 0.793 | 0 | 0.207 | 0.0123 |
| 14 | 256 | 0.795 | 0 | 0.205 | 0.0112 |
| 15 | 256 | 0.744 | 0 | 0.256 | 0.0130 |
| 16 | 256 | 0.805 | 0 | 0.195 | 0.0177 |
| 17 | 256 | 0.739 | 0 | 0.261 | 0.0112 |
| 18 | 256 | 0.751 | 0 | 0.249 | 0.0126 |
| 19 | 256 | 0.727 | 0 | 0.273 | 0.0159 |
| 20 | 256 | 0.656 | 0 | 0.344 | 0.0120 |
| 21 | 256 | 0.603 | 0 | 0.397 | 0.00878 |
| 22 | 256 | 0.533 | 0 | 0.467 | 0.00606 |
| 23 | 256 | 0.549 | 0 | 0.451 | 0.00633 |
| 24 | 256 | 0.476 | 0 | 0.524 | 0.00624 |
| 25 | 256 | 0.516 | 0 | 0.484 | 0.00761 |
| 26 | 256 | 0.526 | 0 | 0.474 | 0.0111 |
| 27 | 256 | 0.321 | 0 | 0.679 | 0.00458 |

## h. Anomalies

- layer 0 alone costs 0.0768 nats, 5.29 times the median layer
- the probe took 3.45 of 3.64 seconds, over the 10% allowed
