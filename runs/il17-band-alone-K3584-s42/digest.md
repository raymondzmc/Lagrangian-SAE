# Digest: il17-band-alone-K3584-s42

## a. Header

- run: il17-band-alone-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - log.validate_at: [0.9, 1.0] -> []
  - optim.clip: (absent) -> torch
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - optim.train_contexts: 20000 -> 0
  - trainable.calibration_batches: 64 -> 250
  - trainable.calibration_contexts: (absent) -> 500
  - ... and 10 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- worse than top-k alone at this budget, as on Qwen3-0.6B

## c. Health flags

- reached the count: no (active_count 2407 against K 3584, -32.8%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 5.67 | 0.405 [+1300.0%] | - | 0.349 [+1525.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.11 | 0.380 [+1506.6%] | - | 0.314 [+1845.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 6.36 | 0.380 [+1573.8%] | - | 0.311 [+1942.7%] |
| active_count, final step (neurons per token; nearer K is better) | 2407 | 3584 | - | 3537 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 6.36 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 6.36 | 2410 | 0.221 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 119 | 0.699 | 0 | 0.301 | 0.116 |
| 1 | 291 | 0.438 | 0 | 0.562 | 0.0665 |
| 2 | 70.5 | 0.597 | 0 | 0.403 | 0.0462 |
| 3 | 71.8 | 0.472 | 0 | 0.528 | 0.0482 |
| 4 | 77.8 | 0.622 | 0 | 0.378 | 0.0591 |
| 5 | 102 | 0.716 | 0 | 0.284 | 0.0547 |
| 6 | 101 | 0.743 | 0 | 0.257 | 0.0504 |
| 7 | 132 | 0.743 | 0 | 0.257 | 0.0458 |
| 8 | 155 | 0.778 | 0 | 0.222 | 0.0332 |
| 9 | 177 | 0.706 | 0 | 0.294 | 0.0322 |
| 10 | 171 | 0.561 | 0 | 0.439 | 0.0337 |
| 11 | 158 | 0.727 | 0 | 0.273 | 0.0289 |
| 12 | 140 | 0.760 | 0 | 0.240 | 0.0247 |
| 13 | 130 | 0.764 | 0 | 0.236 | 0.0210 |
| 14 | 121 | 0.783 | 0 | 0.217 | 0.0203 |
| 15 | 111 | 0.720 | 0 | 0.280 | 0.0226 |
| 16 | 85.3 | 0.694 | 0 | 0.306 | 0.0757 |
| 17 | 66.3 | 0.590 | 0 | 0.410 | 0.0266 |
| 18 | 42.5 | 0.561 | 0 | 0.439 | 0.0271 |
| 19 | 29.3 | 0.508 | 0 | 0.492 | 0.0423 |
| 20 | 17.5 | 0.402 | 0 | 0.598 | 0.0256 |
| 21 | 7.51 | 0.261 | 0 | 0.739 | 0.0203 |
| 22 | 7.06 | 0.317 | 0 | 0.683 | 0.0151 |
| 23 | 3.33 | 0.136 | 0 | 0.864 | 0.0115 |
| 24 | 2.49 | 0.0663 | 0 | 0.934 | 0.0126 |
| 25 | 5.18 | 0.0623 | 0 | 0.938 | 0.0174 |
| 26 | 6.95 | 0.0623 | 0 | 0.938 | 0.0245 |
| 27 | 5.64 | 0.0231 | 0 | 0.977 | 0.0916 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (128): [21, 22, 23, 24, 25, 26, 27]
- the mask needs a scale of 0.873 on its selection numbers to keep exactly K
- the probe took 4.39 of 4.43 seconds, over the 10% allowed
