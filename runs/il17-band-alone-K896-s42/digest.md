# Digest: il17-band-alone-K896-s42

## a. Header

- run: il17-band-alone-K896-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: eefb4a9865
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - log.validate_at: [0.9, 1.0] -> []
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - optim.train_contexts: 20000 -> 0
  - trainable.calibration_batches: 64 -> 250
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.correction: recon_skip -> None
  - ... and 9 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- worse than top-k alone at this budget, as on Qwen3-0.6B

## c. Health flags

- reached the count: no (active_count 866.2 against K 896.0, -3.3%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 7.20 | 0.712 [+911.5%] | - | 0.630 [+1042.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.00 | 0.643 [+988.6%] | - | 0.618 [+1033.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 7.11 | 0.643 [+1005.4%] | - | 0.620 [+1047.4%] |
| active_count, final step (neurons per token; nearer K is better) | 866.2 | 896.0 | - | 873.0 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 7.11 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 7.11 | 866 | 0.158 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 30.0 | 0.656 | 0 | 0.344 | 0.239 |
| 1 | 282 | 0.335 | 0 | 0.665 | 0.0963 |
| 2 | 12.7 | 0.487 | 0 | 0.513 | 0.0631 |
| 3 | 12.8 | 0.373 | 0 | 0.627 | 0.0686 |
| 4 | 12.7 | 0.518 | 0 | 0.482 | 0.0815 |
| 5 | 17.0 | 0.603 | 0 | 0.397 | 0.0746 |
| 6 | 17.5 | 0.625 | 0 | 0.375 | 0.0690 |
| 7 | 26.5 | 0.650 | 0 | 0.350 | 0.0566 |
| 8 | 40.6 | 0.725 | 0 | 0.275 | 0.0495 |
| 9 | 57.0 | 0.666 | 0 | 0.334 | 0.0473 |
| 10 | 54.8 | 0.491 | 0 | 0.509 | 0.0547 |
| 11 | 49.1 | 0.658 | 0 | 0.342 | 0.0455 |
| 12 | 42.1 | 0.692 | 0 | 0.308 | 0.0351 |
| 13 | 46.0 | 0.728 | 0 | 0.272 | 0.0308 |
| 14 | 42.1 | 0.748 | 0 | 0.252 | 0.0315 |
| 15 | 42.6 | 0.688 | 0 | 0.312 | 0.0314 |
| 16 | 24.3 | 0.588 | 0 | 0.412 | 0.115 |
| 17 | 20.8 | 0.520 | 0 | 0.480 | 0.0450 |
| 18 | 13.5 | 0.504 | 0 | 0.496 | 0.0543 |
| 19 | 12.2 | 0.489 | 0 | 0.511 | 0.0874 |
| 20 | 5.48 | 0.344 | 0 | 0.656 | 0.0501 |
| 21 | 1.05 | 0.106 | 0 | 0.894 | 0.0403 |
| 22 | 1.76 | 0.307 | 0 | 0.693 | 0.0311 |
| 23 | 0.427 | 0.0324 | 0 | 0.968 | 0.0254 |
| 24 | 0.296 | 0.0523 | 0 | 0.948 | 0.0277 |
| 25 | 0.192 | 0.0167 | 0 | 0.983 | 0.0363 |
| 26 | 0.337 | 0.0525 | 0 | 0.948 | 0.0463 |
| 27 | 0.275 | 0.0179 | 0 | 0.982 | 0.158 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (32.0): [21, 22, 23, 24, 25, 26, 27]
- layers keeping over three times the uniform count (32.0): [1]
- the probe took 4.86 of 4.94 seconds, over the 10% allowed
