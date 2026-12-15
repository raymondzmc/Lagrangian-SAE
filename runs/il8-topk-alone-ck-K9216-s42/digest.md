# Digest: il8-topk-alone-ck-K9216-s42

## a. Header

- run: il8-topk-alone-ck-K9216-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
- change from the parent: the paper's top-k alone row again (nothing trained, dropped neurons at their mean), at each budget and with its checkpoint kept
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- far above every trained arm; a reference row

## c. Health flags

- reached the count: yes (active_count 9216 against K 9216, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 3.95 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 4.05 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 4.05 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9216 | - | - | - |
| trained numbers (count) | 0 | - | - | - |
| training steps (count) | 0 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 4.05 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 4.05 | 9220 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 256 | 0.577 | 0 | 0.423 | 0.0380 |
| 1 | 256 | 0.419 | 0 | 0.581 | 0.00523 |
| 2 | 256 | 0.528 | 0 | 0.472 | 0.00868 |
| 3 | 256 | 0.544 | 0 | 0.456 | 0.00667 |
| 4 | 256 | 0.411 | 0 | 0.589 | 0.0115 |
| 5 | 256 | 0.458 | 0 | 0.542 | 0.0214 |
| 6 | 256 | 0.482 | 0 | 0.518 | 0.0257 |
| 7 | 256 | 0.686 | 0 | 0.314 | 0.0186 |
| 8 | 256 | 0.764 | 0 | 0.236 | 0.0244 |
| 9 | 256 | 0.750 | 0 | 0.250 | 0.0282 |
| 10 | 256 | 0.739 | 0 | 0.261 | 0.0287 |
| 11 | 256 | 0.736 | 0 | 0.264 | 0.0244 |
| 12 | 256 | 0.691 | 0 | 0.309 | 0.0230 |
| 13 | 256 | 0.763 | 0 | 0.237 | 0.0229 |
| 14 | 256 | 0.760 | 0 | 0.240 | 0.0247 |
| 15 | 256 | 0.804 | 0 | 0.196 | 0.0208 |
| 16 | 256 | 0.684 | 0 | 0.316 | 0.0172 |
| 17 | 256 | 0.765 | 0 | 0.235 | 0.0150 |
| 18 | 256 | 0.810 | 0 | 0.190 | 0.0197 |
| 19 | 256 | 0.682 | 0 | 0.318 | 0.0133 |
| 20 | 256 | 0.763 | 0 | 0.237 | 0.0131 |
| 21 | 256 | 0.840 | 0 | 0.160 | 0.0158 |
| 22 | 256 | 0.748 | 0 | 0.252 | 0.0164 |
| 23 | 256 | 0.636 | 0 | 0.364 | 0.0197 |
| 24 | 256 | 0.535 | 0 | 0.465 | 0.0134 |
| 25 | 256 | 0.591 | 0 | 0.409 | 0.0124 |
| 26 | 256 | 0.530 | 0 | 0.470 | 0.0110 |
| 27 | 256 | 0.517 | 0 | 0.483 | 0.00986 |
| 28 | 256 | 0.528 | 0 | 0.472 | 0.0132 |
| 29 | 256 | 0.403 | 0 | 0.597 | 0.0114 |
| 30 | 256 | 0.354 | 0 | 0.646 | 0.00990 |
| 31 | 256 | 0.362 | 0 | 0.638 | 0.0109 |
| 32 | 256 | 0.418 | 0 | 0.582 | 0.0158 |
| 33 | 256 | 0.397 | 0 | 0.603 | 0.0133 |
| 34 | 256 | 0.202 | 0 | 0.798 | 0.0155 |
| 35 | 256 | 0.557 | 0 | 0.443 | 0.0205 |

## h. Anomalies

- the probe took 3.07 of 3.10 seconds, over the 10% allowed
