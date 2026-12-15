# Digest: il8-topk-alone-ck-K4608-s42

## a. Header

- run: il8-topk-alone-ck-K4608-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
- change from the parent: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- far above every trained arm; a reference row

## c. Health flags

- reached the count: yes (active_count 4608 against K 4608, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 5.30 | - | - | 0.542 [+878.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 5.50 | - | - | 0.488 [+1027.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 5.50 | - | - | 0.478 [+1051.0%] |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | 4568 |
| trained numbers (count) | 0 | - | - | 1208549376 |
| training steps (count) | 0 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 5.50 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 5.50 | 4610 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 128 | 0.565 | 0 | 0.435 | 0.0512 |
| 1 | 128 | 0.393 | 0 | 0.607 | 0.00516 |
| 2 | 128 | 0.491 | 0 | 0.509 | 0.00925 |
| 3 | 128 | 0.495 | 0 | 0.505 | 0.00898 |
| 4 | 128 | 0.354 | 0 | 0.646 | 0.0161 |
| 5 | 128 | 0.396 | 0 | 0.604 | 0.0281 |
| 6 | 128 | 0.415 | 0 | 0.585 | 0.0318 |
| 7 | 128 | 0.624 | 0 | 0.376 | 0.0226 |
| 8 | 128 | 0.712 | 0 | 0.288 | 0.0288 |
| 9 | 128 | 0.699 | 0 | 0.301 | 0.0338 |
| 10 | 128 | 0.683 | 0 | 0.317 | 0.0331 |
| 11 | 128 | 0.681 | 0 | 0.319 | 0.0281 |
| 12 | 128 | 0.623 | 0 | 0.377 | 0.0268 |
| 13 | 128 | 0.716 | 0 | 0.284 | 0.0303 |
| 14 | 128 | 0.708 | 0 | 0.292 | 0.0260 |
| 15 | 128 | 0.760 | 0 | 0.240 | 0.0242 |
| 16 | 128 | 0.648 | 0 | 0.352 | 0.0206 |
| 17 | 128 | 0.730 | 0 | 0.270 | 0.0192 |
| 18 | 128 | 0.778 | 0 | 0.222 | 0.0195 |
| 19 | 128 | 0.653 | 0 | 0.347 | 0.0172 |
| 20 | 128 | 0.712 | 0 | 0.288 | 0.0157 |
| 21 | 128 | 0.817 | 0 | 0.183 | 0.0215 |
| 22 | 128 | 0.716 | 0 | 0.284 | 0.0214 |
| 23 | 128 | 0.589 | 0 | 0.411 | 0.0241 |
| 24 | 128 | 0.486 | 0 | 0.514 | 0.0173 |
| 25 | 128 | 0.521 | 0 | 0.479 | 0.0149 |
| 26 | 128 | 0.462 | 0 | 0.538 | 0.0140 |
| 27 | 128 | 0.434 | 0 | 0.566 | 0.0132 |
| 28 | 128 | 0.477 | 0 | 0.523 | 0.0165 |
| 29 | 128 | 0.319 | 0 | 0.681 | 0.0138 |
| 30 | 128 | 0.292 | 0 | 0.708 | 0.0141 |
| 31 | 128 | 0.346 | 0 | 0.654 | 0.0241 |
| 32 | 128 | 0.391 | 0 | 0.609 | 0.0279 |
| 33 | 128 | 0.398 | 0 | 0.602 | 0.0193 |
| 34 | 128 | 0.202 | 0 | 0.798 | 0.0232 |
| 35 | 128 | 0.602 | 0 | 0.398 | 0.0380 |

## h. Anomalies

- the probe took 3.05 of 3.09 seconds, over the 10% allowed
