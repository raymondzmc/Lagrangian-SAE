# Digest: il06-band-alone-K1792-s42

## a. Header

- run: il06-band-alone-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 2a9f98e8f9
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - log.validate_at: [0.9, 1.0] -> []
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - optim.train_contexts: 40000 -> 0
  - trainable.calibration_batches: 16 -> 63
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.correction: recon_skip -> None
  - ... and 8 more keys

## b. Hypothesis and predictions

**Hypothesis**

M3 (P) of the published baselines. The bands were never trained, and a band symmetric in percentile spends half a skewed neuron's budget on its weak side.

**Predictions**

- the count with every layer masked is above K before any rescaling
- at exactly K the KL is far above every arm with a trained correction, and below top-k alone (2.63 at 64 a layer)

## c. Health flags

- reached the count: no (active_count 1709 against K 1792, -4.6%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 4.78 | 0.430 [+1010.9%] | - | 0.361 [+1226.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 5.61 | 0.422 [+1228.6%] | - | 0.358 [+1466.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 5.66 | 0.422 [+1239.8%] | - | 0.352 [+1509.6%] |
| active_count, final step (neurons per token; nearer K is better) | 1709 | 1792 | - | 1787 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 5.66 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 5.66 | 1710 | 0.247 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 65.0 | 0.685 | 0 | 0.315 | 0.734 |
| 1 | 51.8 | 0.519 | 0 | 0.481 | 0.0781 |
| 2 | 60.7 | 0.619 | 0 | 0.381 | 0.0726 |
| 3 | 59.6 | 0.614 | 0 | 0.386 | 0.0704 |
| 4 | 64.4 | 0.688 | 0 | 0.312 | 0.0651 |
| 5 | 75.3 | 0.728 | 0 | 0.272 | 0.0606 |
| 6 | 81.1 | 0.790 | 0 | 0.210 | 0.0547 |
| 7 | 93.4 | 0.763 | 0 | 0.237 | 0.0459 |
| 8 | 109 | 0.793 | 0 | 0.207 | 0.0326 |
| 9 | 115 | 0.743 | 0 | 0.257 | 0.0320 |
| 10 | 108 | 0.640 | 0 | 0.360 | 0.0372 |
| 11 | 103 | 0.755 | 0 | 0.245 | 0.0312 |
| 12 | 106 | 0.756 | 0 | 0.244 | 0.0278 |
| 13 | 98.0 | 0.760 | 0 | 0.240 | 0.0221 |
| 14 | 91.6 | 0.752 | 0 | 0.248 | 0.0249 |
| 15 | 88.3 | 0.695 | 0 | 0.305 | 0.0276 |
| 16 | 73.8 | 0.694 | 0 | 0.306 | 0.0700 |
| 17 | 62.4 | 0.622 | 0 | 0.378 | 0.0346 |
| 18 | 45.9 | 0.619 | 0 | 0.381 | 0.0388 |
| 19 | 35.6 | 0.554 | 0 | 0.446 | 0.0542 |
| 20 | 23.0 | 0.426 | 0 | 0.574 | 0.0485 |
| 21 | 15.6 | 0.326 | 0 | 0.674 | 0.0433 |
| 22 | 11.7 | 0.245 | 0 | 0.755 | 0.0297 |
| 23 | 8.63 | 0.189 | 0 | 0.811 | 0.0220 |
| 24 | 10.1 | 0.157 | 0 | 0.843 | 0.0217 |
| 25 | 14.1 | 0.186 | 0 | 0.814 | 0.0249 |
| 26 | 18.0 | 0.228 | 0 | 0.772 | 0.0428 |
| 27 | 19.2 | 0.113 | 0 | 0.887 | 0.121 |

## h. Anomalies

- layer 0 alone costs 0.734 nats, 17.2 times the median layer
- the probe took 6.99 of 7.31 seconds, over the 10% allowed
