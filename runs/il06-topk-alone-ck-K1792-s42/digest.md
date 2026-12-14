# Digest: il06-topk-alone-ck-K1792-s42

## a. Header

- run: il06-topk-alone-ck-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 0b856efe65
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 2.63 | 0.430 [+510.7%] | - | 0.361 [+629.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 2.91 | 0.422 [+589.3%] | - | 0.358 [+713.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 2.91 | 0.422 [+589.3%] | - | 0.352 [+728.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1787 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 2.91 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 2.91 | 1790 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 64.0 | 0.694 | 0 | 0.306 | 0.711 |
| 1 | 64.0 | 0.554 | 0 | 0.446 | 0.0760 |
| 2 | 64.0 | 0.631 | 0 | 0.369 | 0.0750 |
| 3 | 64.0 | 0.642 | 0 | 0.358 | 0.0765 |
| 4 | 64.0 | 0.718 | 0 | 0.282 | 0.0663 |
| 5 | 64.0 | 0.754 | 0 | 0.246 | 0.0630 |
| 6 | 64.0 | 0.819 | 0 | 0.181 | 0.0566 |
| 7 | 64.0 | 0.792 | 0 | 0.208 | 0.0424 |
| 8 | 64.0 | 0.805 | 0 | 0.195 | 0.0333 |
| 9 | 64.0 | 0.761 | 0 | 0.239 | 0.0293 |
| 10 | 64.0 | 0.676 | 0 | 0.324 | 0.0320 |
| 11 | 64.0 | 0.776 | 0 | 0.224 | 0.0268 |
| 12 | 64.0 | 0.767 | 0 | 0.233 | 0.0250 |
| 13 | 64.0 | 0.769 | 0 | 0.231 | 0.0219 |
| 14 | 64.0 | 0.772 | 0 | 0.228 | 0.0214 |
| 15 | 64.0 | 0.714 | 0 | 0.286 | 0.0260 |
| 16 | 64.0 | 0.764 | 0 | 0.236 | 0.0431 |
| 17 | 64.0 | 0.698 | 0 | 0.302 | 0.0267 |
| 18 | 64.0 | 0.709 | 0 | 0.291 | 0.0308 |
| 19 | 64.0 | 0.666 | 0 | 0.334 | 0.0459 |
| 20 | 64.0 | 0.595 | 0 | 0.405 | 0.0366 |
| 21 | 64.0 | 0.535 | 0 | 0.465 | 0.0291 |
| 22 | 64.0 | 0.446 | 0 | 0.554 | 0.0206 |
| 23 | 64.0 | 0.443 | 0 | 0.557 | 0.0194 |
| 24 | 64.0 | 0.379 | 0 | 0.621 | 0.0211 |
| 25 | 64.0 | 0.394 | 0 | 0.606 | 0.0295 |
| 26 | 64.0 | 0.399 | 0 | 0.601 | 0.0426 |
| 27 | 64.0 | 0.278 | 0 | 0.722 | 0.0302 |

## h. Anomalies

- layer 0 alone costs 0.711 nats, 22.2 times the median layer
- the probe took 3.47 of 3.66 seconds, over the 10% allowed
