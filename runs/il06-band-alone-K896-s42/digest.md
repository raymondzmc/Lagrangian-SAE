# Digest: il06-band-alone-K896-s42

## a. Header

- run: il06-band-alone-K896-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 2a9f98e8f9
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 0 steps; mask kind band; correction none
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

- reached the count: yes (active_count 897.5 against K 896.0, +0.2%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 5.48 | 0.548 [+899.3%] | - | 0.459 [+1094.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.35 | 0.529 [+1098.7%] | - | 0.447 [+1320.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 6.38 | 0.529 [+1105.0%] | - | 0.447 [+1328.3%] |
| active_count, final step (neurons per token; nearer K is better) | 897.5 | 896.0 | - | 894.5 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 6.38 nats
- step 0: active_count within 1% of K from here on

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 6.38 | 898 | 0.222 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 32.9 | 0.657 | 0 | 0.343 | 1.01 |
| 1 | 24.5 | 0.472 | 0 | 0.528 | 0.108 |
| 2 | 28.9 | 0.607 | 0 | 0.393 | 0.0864 |
| 3 | 26.0 | 0.564 | 0 | 0.436 | 0.0918 |
| 4 | 25.2 | 0.627 | 0 | 0.373 | 0.0803 |
| 5 | 30.0 | 0.667 | 0 | 0.333 | 0.0749 |
| 6 | 33.3 | 0.734 | 0 | 0.266 | 0.0663 |
| 7 | 41.3 | 0.712 | 0 | 0.288 | 0.0542 |
| 8 | 53.6 | 0.756 | 0 | 0.244 | 0.0398 |
| 9 | 60.7 | 0.701 | 0 | 0.299 | 0.0397 |
| 10 | 54.1 | 0.586 | 0 | 0.414 | 0.0442 |
| 11 | 49.5 | 0.708 | 0 | 0.292 | 0.0365 |
| 12 | 53.4 | 0.718 | 0 | 0.282 | 0.0331 |
| 13 | 51.9 | 0.726 | 0 | 0.274 | 0.0264 |
| 14 | 49.9 | 0.725 | 0 | 0.275 | 0.0296 |
| 15 | 52.1 | 0.664 | 0 | 0.336 | 0.0329 |
| 16 | 44.4 | 0.662 | 0 | 0.338 | 0.0844 |
| 17 | 37.2 | 0.586 | 0 | 0.414 | 0.0454 |
| 18 | 29.4 | 0.600 | 0 | 0.400 | 0.0491 |
| 19 | 24.9 | 0.553 | 0 | 0.447 | 0.0724 |
| 20 | 14.8 | 0.407 | 0 | 0.593 | 0.0645 |
| 21 | 10.8 | 0.292 | 0 | 0.708 | 0.0580 |
| 22 | 9.59 | 0.253 | 0 | 0.747 | 0.0426 |
| 23 | 7.27 | 0.202 | 0 | 0.798 | 0.0320 |
| 24 | 7.57 | 0.174 | 0 | 0.826 | 0.0312 |
| 25 | 8.49 | 0.205 | 0 | 0.795 | 0.0348 |
| 26 | 13.7 | 0.301 | 0 | 0.699 | 0.0600 |
| 27 | 22.0 | 0.207 | 0 | 0.793 | 0.155 |

## h. Anomalies

- layer 0 alone costs 1.01 nats, 18.7 times the median layer
- the probe took 5.81 of 5.98 seconds, over the 10% allowed
