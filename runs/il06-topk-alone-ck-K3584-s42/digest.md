# Digest: il06-topk-alone-ck-K3584-s42

## a. Header

- run: il06-topk-alone-ck-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 0b856efe65
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.50 | 0.334 [+349.4%] | - | 0.284 [+428.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.63 | 0.318 [+411.3%] | - | 0.273 [+496.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 1.63 | 0.318 [+411.3%] | - | 0.273 [+496.8%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3581 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 1.63 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 1.63 | 3580 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 128 | 0.707 | 0 | 0.293 | 0.728 |
| 1 | 128 | 0.578 | 0 | 0.422 | 0.0578 |
| 2 | 128 | 0.649 | 0 | 0.351 | 0.0639 |
| 3 | 128 | 0.659 | 0 | 0.341 | 0.0631 |
| 4 | 128 | 0.735 | 0 | 0.265 | 0.0567 |
| 5 | 128 | 0.769 | 0 | 0.231 | 0.0498 |
| 6 | 128 | 0.830 | 0 | 0.170 | 0.0456 |
| 7 | 128 | 0.807 | 0 | 0.193 | 0.0349 |
| 8 | 128 | 0.813 | 0 | 0.187 | 0.0270 |
| 9 | 128 | 0.772 | 0 | 0.228 | 0.0236 |
| 10 | 128 | 0.693 | 0 | 0.307 | 0.0262 |
| 11 | 128 | 0.791 | 0 | 0.209 | 0.0209 |
| 12 | 128 | 0.781 | 0 | 0.219 | 0.0192 |
| 13 | 128 | 0.783 | 0 | 0.217 | 0.0178 |
| 14 | 128 | 0.786 | 0 | 0.214 | 0.0160 |
| 15 | 128 | 0.730 | 0 | 0.270 | 0.0200 |
| 16 | 128 | 0.789 | 0 | 0.211 | 0.0291 |
| 17 | 128 | 0.720 | 0 | 0.280 | 0.0186 |
| 18 | 128 | 0.734 | 0 | 0.266 | 0.0212 |
| 19 | 128 | 0.703 | 0 | 0.297 | 0.0291 |
| 20 | 128 | 0.632 | 0 | 0.368 | 0.0228 |
| 21 | 128 | 0.580 | 0 | 0.420 | 0.0166 |
| 22 | 128 | 0.498 | 0 | 0.502 | 0.0113 |
| 23 | 128 | 0.508 | 0 | 0.492 | 0.0113 |
| 24 | 128 | 0.434 | 0 | 0.566 | 0.0114 |
| 25 | 128 | 0.473 | 0 | 0.527 | 0.0175 |
| 26 | 128 | 0.481 | 0 | 0.519 | 0.0248 |
| 27 | 128 | 0.311 | 0 | 0.689 | 0.0120 |

## h. Anomalies

- layer 0 alone costs 0.728 nats, 30.9 times the median layer
- the probe took 3.48 of 3.67 seconds, over the 10% allowed
