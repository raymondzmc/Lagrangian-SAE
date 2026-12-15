# Digest: il8-topk-alone-ck-K2304-s42

## a. Header

- run: il8-topk-alone-ck-K2304-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
- change from the parent: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- far above every trained arm; a reference row

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 5.84 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 5.91 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 5.91 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 0 | - | - | - |
| training steps (count) | 0 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 5.91 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 5.91 | 2300 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 64.0 | 0.553 | 0 | 0.447 | 0.0770 |
| 1 | 64.0 | 0.363 | 0 | 0.637 | 0.00827 |
| 2 | 64.0 | 0.453 | 0 | 0.547 | 0.0104 |
| 3 | 64.0 | 0.448 | 0 | 0.552 | 0.0119 |
| 4 | 64.0 | 0.300 | 0 | 0.700 | 0.0216 |
| 5 | 64.0 | 0.342 | 0 | 0.658 | 0.0287 |
| 6 | 64.0 | 0.363 | 0 | 0.637 | 0.0439 |
| 7 | 64.0 | 0.586 | 0 | 0.414 | 0.0269 |
| 8 | 64.0 | 0.767 | 0 | 0.233 | 0.0337 |
| 9 | 64.0 | 0.815 | 0 | 0.185 | 0.0373 |
| 10 | 64.0 | 0.705 | 0 | 0.295 | 0.0353 |
| 11 | 64.0 | 0.665 | 0 | 0.335 | 0.0315 |
| 12 | 64.0 | 0.604 | 0 | 0.396 | 0.0336 |
| 13 | 64.0 | 0.698 | 0 | 0.302 | 0.0290 |
| 14 | 64.0 | 0.681 | 0 | 0.319 | 0.0292 |
| 15 | 64.0 | 0.740 | 0 | 0.260 | 0.0263 |
| 16 | 64.0 | 0.637 | 0 | 0.363 | 0.0224 |
| 17 | 64.0 | 0.716 | 0 | 0.284 | 0.0218 |
| 18 | 64.0 | 0.766 | 0 | 0.234 | 0.0220 |
| 19 | 64.0 | 0.641 | 0 | 0.359 | 0.0179 |
| 20 | 64.0 | 0.695 | 0 | 0.305 | 0.0198 |
| 21 | 64.0 | 0.800 | 0 | 0.200 | 0.0233 |
| 22 | 64.0 | 0.680 | 0 | 0.320 | 0.0272 |
| 23 | 64.0 | 0.572 | 0 | 0.428 | 0.0301 |
| 24 | 64.0 | 0.459 | 0 | 0.541 | 0.0224 |
| 25 | 64.0 | 0.487 | 0 | 0.513 | 0.0193 |
| 26 | 64.0 | 0.429 | 0 | 0.571 | 0.0180 |
| 27 | 64.0 | 0.444 | 0 | 0.556 | 0.0188 |
| 28 | 64.0 | 0.473 | 0 | 0.527 | 0.0202 |
| 29 | 64.0 | 0.301 | 0 | 0.699 | 0.0189 |
| 30 | 64.0 | 0.256 | 0 | 0.744 | 0.0219 |
| 31 | 64.0 | 0.318 | 0 | 0.682 | 0.0333 |
| 32 | 64.0 | 0.381 | 0 | 0.619 | 0.0310 |
| 33 | 64.0 | 0.384 | 0 | 0.616 | 0.0263 |
| 34 | 64.0 | 0.214 | 0 | 0.786 | 0.0315 |
| 35 | 64.0 | 0.660 | 0 | 0.340 | 0.0706 |

## h. Anomalies

- the probe took 3.05 of 3.10 seconds, over the 10% allowed
