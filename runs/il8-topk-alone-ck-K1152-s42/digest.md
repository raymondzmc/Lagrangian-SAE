# Digest: il8-topk-alone-ck-K1152-s42

## a. Header

- run: il8-topk-alone-ck-K1152-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
- git commit: d6b16013d3
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
- change from the parent: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- far above every trained arm; a reference row

## c. Health flags

- reached the count: yes (active_count 1152 against K 1152, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 6.28 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.25 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 6.25 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1152 | - | - | - |
| trained numbers (count) | 0 | - | - | - |
| training steps (count) | 0 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 6.25 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 6.25 | 1150 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 32.0 | 0.539 | 0 | 0.461 | 0.138 |
| 1 | 32.0 | 0.327 | 0 | 0.673 | 0.0102 |
| 2 | 32.0 | 0.413 | 0 | 0.587 | 0.0131 |
| 3 | 32.0 | 0.402 | 0 | 0.598 | 0.0147 |
| 4 | 32.0 | 0.248 | 0 | 0.752 | 0.0257 |
| 5 | 32.0 | 0.296 | 0 | 0.704 | 0.0337 |
| 6 | 32.0 | 0.325 | 0 | 0.675 | 0.0476 |
| 7 | 32.0 | 0.538 | 0 | 0.462 | 0.0336 |
| 8 | 32.0 | 0.765 | 0 | 0.235 | 0.0371 |
| 9 | 32.0 | 0.819 | 0 | 0.181 | 0.0394 |
| 10 | 32.0 | 0.677 | 0 | 0.323 | 0.0393 |
| 11 | 32.0 | 0.635 | 0 | 0.365 | 0.0361 |
| 12 | 32.0 | 0.568 | 0 | 0.432 | 0.0393 |
| 13 | 32.0 | 0.661 | 0 | 0.339 | 0.0319 |
| 14 | 32.0 | 0.641 | 0 | 0.359 | 0.0325 |
| 15 | 32.0 | 0.709 | 0 | 0.291 | 0.0297 |
| 16 | 32.0 | 0.607 | 0 | 0.393 | 0.0235 |
| 17 | 32.0 | 0.682 | 0 | 0.318 | 0.0263 |
| 18 | 32.0 | 0.735 | 0 | 0.265 | 0.0235 |
| 19 | 32.0 | 0.603 | 0 | 0.397 | 0.0209 |
| 20 | 32.0 | 0.651 | 0 | 0.349 | 0.0215 |
| 21 | 32.0 | 0.773 | 0 | 0.227 | 0.0258 |
| 22 | 32.0 | 0.627 | 0 | 0.373 | 0.0307 |
| 23 | 32.0 | 0.518 | 0 | 0.482 | 0.0355 |
| 24 | 32.0 | 0.412 | 0 | 0.588 | 0.0276 |
| 25 | 32.0 | 0.446 | 0 | 0.554 | 0.0228 |
| 26 | 32.0 | 0.386 | 0 | 0.614 | 0.0235 |
| 27 | 32.0 | 0.408 | 0 | 0.592 | 0.0247 |
| 28 | 32.0 | 0.426 | 0 | 0.574 | 0.0273 |
| 29 | 32.0 | 0.276 | 0 | 0.724 | 0.0285 |
| 30 | 32.0 | 0.216 | 0 | 0.784 | 0.0267 |
| 31 | 32.0 | 0.281 | 0 | 0.719 | 0.0417 |
| 32 | 32.0 | 0.330 | 0 | 0.670 | 0.0343 |
| 33 | 32.0 | 0.315 | 0 | 0.685 | 0.0337 |
| 34 | 32.0 | 0.192 | 0 | 0.808 | 0.0411 |
| 35 | 32.0 | 0.577 | 0 | 0.423 | 0.116 |

## h. Anomalies

- the probe took 3.25 of 3.28 seconds, over the 10% allowed
