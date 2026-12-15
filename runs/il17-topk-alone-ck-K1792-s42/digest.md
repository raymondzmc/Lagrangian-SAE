# Digest: il17-topk-alone-ck-K1792-s42

## a. Header

- run: il17-topk-alone-ck-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 5.36 | 0.548 [+878.5%] | - | 0.473 [+1034.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 4.97 | 0.510 [+874.7%] | - | 0.436 [+1041.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 4.97 | 0.510 [+874.7%] | - | 0.437 [+1037.0%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1762 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 4.97 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 4.97 | 1790 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 64.0 | 0.700 | 0 | 0.300 | 0.684 |
| 1 | 64.0 | 0.469 | 0 | 0.531 | 0.0778 |
| 2 | 64.0 | 0.615 | 0 | 0.385 | 0.0638 |
| 3 | 64.0 | 0.491 | 0 | 0.509 | 0.0628 |
| 4 | 64.0 | 0.644 | 0 | 0.356 | 0.0788 |
| 5 | 64.0 | 0.737 | 0 | 0.263 | 0.0646 |
| 6 | 64.0 | 0.761 | 0 | 0.239 | 0.0540 |
| 7 | 64.0 | 0.749 | 0 | 0.251 | 0.0508 |
| 8 | 64.0 | 0.769 | 0 | 0.231 | 0.0419 |
| 9 | 64.0 | 0.715 | 0 | 0.285 | 0.0387 |
| 10 | 64.0 | 0.572 | 0 | 0.428 | 0.0404 |
| 11 | 64.0 | 0.745 | 0 | 0.255 | 0.0318 |
| 12 | 64.0 | 0.767 | 0 | 0.233 | 0.0303 |
| 13 | 64.0 | 0.760 | 0 | 0.240 | 0.0232 |
| 14 | 64.0 | 0.784 | 0 | 0.216 | 0.0227 |
| 15 | 64.0 | 0.736 | 0 | 0.264 | 0.0256 |
| 16 | 64.0 | 0.768 | 0 | 0.232 | 0.0495 |
| 17 | 64.0 | 0.653 | 0 | 0.347 | 0.0267 |
| 18 | 64.0 | 0.668 | 0 | 0.332 | 0.0269 |
| 19 | 64.0 | 0.633 | 0 | 0.367 | 0.0398 |
| 20 | 64.0 | 0.537 | 0 | 0.463 | 0.0261 |
| 21 | 64.0 | 0.522 | 0 | 0.478 | 0.0217 |
| 22 | 64.0 | 0.441 | 0 | 0.559 | 0.0163 |
| 23 | 64.0 | 0.402 | 0 | 0.598 | 0.0161 |
| 24 | 64.0 | 0.351 | 0 | 0.649 | 0.0199 |
| 25 | 64.0 | 0.310 | 0 | 0.690 | 0.0282 |
| 26 | 64.0 | 0.271 | 0 | 0.729 | 0.0375 |
| 27 | 64.0 | 0.375 | 0 | 0.625 | 0.0500 |

## h. Anomalies

- layer 0 alone costs 0.684 nats, 17.7 times the median layer
- the probe took 3.14 of 3.18 seconds, over the 10% allowed
