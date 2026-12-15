# Digest: il17-topk-alone-ck-K896-s42

## a. Header

- run: il17-topk-alone-ck-K896-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 8.00 | 0.712 [+1024.0%] | - | 0.630 [+1169.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.40 | 0.643 [+1050.7%] | - | 0.618 [+1097.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 7.40 | 0.643 [+1050.7%] | - | 0.620 [+1094.5%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 873.0 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 7.40 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 7.40 | 896 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 32.0 | 0.688 | 0 | 0.312 | 1.23 |
| 1 | 32.0 | 0.437 | 0 | 0.563 | 0.0857 |
| 2 | 32.0 | 0.584 | 0 | 0.416 | 0.0783 |
| 3 | 32.0 | 0.472 | 0 | 0.528 | 0.0731 |
| 4 | 32.0 | 0.632 | 0 | 0.368 | 0.0907 |
| 5 | 32.0 | 0.737 | 0 | 0.263 | 0.0743 |
| 6 | 32.0 | 0.743 | 0 | 0.257 | 0.0633 |
| 7 | 32.0 | 0.733 | 0 | 0.267 | 0.0535 |
| 8 | 32.0 | 0.752 | 0 | 0.248 | 0.0482 |
| 9 | 32.0 | 0.687 | 0 | 0.313 | 0.0448 |
| 10 | 32.0 | 0.542 | 0 | 0.458 | 0.0494 |
| 11 | 32.0 | 0.727 | 0 | 0.273 | 0.0385 |
| 12 | 32.0 | 0.746 | 0 | 0.254 | 0.0340 |
| 13 | 32.0 | 0.745 | 0 | 0.255 | 0.0286 |
| 14 | 32.0 | 0.763 | 0 | 0.237 | 0.0287 |
| 15 | 32.0 | 0.709 | 0 | 0.291 | 0.0302 |
| 16 | 32.0 | 0.729 | 0 | 0.271 | 0.0712 |
| 17 | 32.0 | 0.612 | 0 | 0.388 | 0.0354 |
| 18 | 32.0 | 0.618 | 0 | 0.382 | 0.0379 |
| 19 | 32.0 | 0.582 | 0 | 0.418 | 0.0550 |
| 20 | 32.0 | 0.492 | 0 | 0.508 | 0.0379 |
| 21 | 32.0 | 0.484 | 0 | 0.516 | 0.0360 |
| 22 | 32.0 | 0.429 | 0 | 0.571 | 0.0269 |
| 23 | 32.0 | 0.364 | 0 | 0.636 | 0.0254 |
| 24 | 32.0 | 0.337 | 0 | 0.663 | 0.0316 |
| 25 | 32.0 | 0.315 | 0 | 0.685 | 0.0436 |
| 26 | 32.0 | 0.309 | 0 | 0.691 | 0.0554 |
| 27 | 32.0 | 0.369 | 0 | 0.631 | 0.0977 |

## h. Anomalies

- layer 0 alone costs 1.23 nats, 25.5 times the median layer
- the probe took 3.15 of 3.19 seconds, over the 10% allowed
