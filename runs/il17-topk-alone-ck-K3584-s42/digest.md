# Digest: il17-topk-alone-ck-K3584-s42

## a. Header

- run: il17-topk-alone-ck-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 0 steps; mask kind topk_layer; correction none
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

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 3.01 | 0.405 [+644.0%] | - | 0.349 [+763.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 2.40 | 0.380 [+532.7%] | - | 0.314 [+666.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 2.40 | 0.380 [+532.7%] | - | 0.311 [+672.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3537 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 2.40 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 2.40 | 3580 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 128 | 0.710 | 0 | 0.290 | 0.0934 |
| 1 | 128 | 0.500 | 0 | 0.500 | 0.0618 |
| 2 | 128 | 0.644 | 0 | 0.356 | 0.0607 |
| 3 | 128 | 0.514 | 0 | 0.486 | 0.0542 |
| 4 | 128 | 0.670 | 0 | 0.330 | 0.0658 |
| 5 | 128 | 0.760 | 0 | 0.240 | 0.0556 |
| 6 | 128 | 0.789 | 0 | 0.211 | 0.0505 |
| 7 | 128 | 0.783 | 0 | 0.217 | 0.0464 |
| 8 | 128 | 0.800 | 0 | 0.200 | 0.0367 |
| 9 | 128 | 0.746 | 0 | 0.254 | 0.0324 |
| 10 | 128 | 0.608 | 0 | 0.392 | 0.0342 |
| 11 | 128 | 0.779 | 0 | 0.221 | 0.0261 |
| 12 | 128 | 0.796 | 0 | 0.204 | 0.0243 |
| 13 | 128 | 0.793 | 0 | 0.207 | 0.0182 |
| 14 | 128 | 0.812 | 0 | 0.188 | 0.0178 |
| 15 | 128 | 0.755 | 0 | 0.245 | 0.0199 |
| 16 | 128 | 0.797 | 0 | 0.203 | 0.0320 |
| 17 | 128 | 0.683 | 0 | 0.317 | 0.0197 |
| 18 | 128 | 0.690 | 0 | 0.310 | 0.0184 |
| 19 | 128 | 0.679 | 0 | 0.321 | 0.0260 |
| 20 | 128 | 0.589 | 0 | 0.411 | 0.0165 |
| 21 | 128 | 0.577 | 0 | 0.423 | 0.0118 |
| 22 | 128 | 0.485 | 0 | 0.515 | 0.00959 |
| 23 | 128 | 0.452 | 0 | 0.548 | 0.00915 |
| 24 | 128 | 0.357 | 0 | 0.643 | 0.0112 |
| 25 | 128 | 0.349 | 0 | 0.651 | 0.0185 |
| 26 | 128 | 0.273 | 0 | 0.727 | 0.0237 |
| 27 | 128 | 0.318 | 0 | 0.682 | 0.0211 |

## h. Anomalies

- the probe took 3.14 of 3.18 seconds, over the 10% allowed
