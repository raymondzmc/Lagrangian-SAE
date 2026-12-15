# Digest: il17-band-alone-K1792-s42

## a. Header

- run: il17-band-alone-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 0 steps; mask kind band; correction none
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

- reached the count: no (active_count 1426 against K 1792, -20.4%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 6.45 | 0.548 [+1076.7%] | - | 0.473 [+1264.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.56 | 0.510 [+1186.4%] | - | 0.436 [+1406.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 6.68 | 0.510 [+1210.2%] | - | 0.437 [+1428.3%] |
| active_count, final step (neurons per token; nearer K is better) | 1426 | 1792 | - | 1762 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 6.68 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 6.68 | 1430 | 0.191 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 59.8 | 0.682 | 0 | 0.318 | 0.162 |
| 1 | 272 | 0.391 | 0 | 0.609 | 0.0770 |
| 2 | 30.7 | 0.548 | 0 | 0.452 | 0.0516 |
| 3 | 31.1 | 0.426 | 0 | 0.574 | 0.0604 |
| 4 | 32.0 | 0.574 | 0 | 0.426 | 0.0745 |
| 5 | 43.0 | 0.667 | 0 | 0.333 | 0.0639 |
| 6 | 43.3 | 0.693 | 0 | 0.307 | 0.0621 |
| 7 | 61.8 | 0.706 | 0 | 0.294 | 0.0508 |
| 8 | 79.1 | 0.754 | 0 | 0.246 | 0.0408 |
| 9 | 103 | 0.692 | 0 | 0.308 | 0.0385 |
| 10 | 103 | 0.542 | 0 | 0.458 | 0.0432 |
| 11 | 96.1 | 0.713 | 0 | 0.287 | 0.0369 |
| 12 | 84.5 | 0.742 | 0 | 0.258 | 0.0293 |
| 13 | 83.7 | 0.762 | 0 | 0.238 | 0.0262 |
| 14 | 76.4 | 0.775 | 0 | 0.225 | 0.0249 |
| 15 | 70.5 | 0.709 | 0 | 0.291 | 0.0272 |
| 16 | 51.2 | 0.657 | 0 | 0.343 | 0.0958 |
| 17 | 39.2 | 0.565 | 0 | 0.435 | 0.0345 |
| 18 | 24.4 | 0.543 | 0 | 0.457 | 0.0379 |
| 19 | 20.3 | 0.529 | 0 | 0.471 | 0.0599 |
| 20 | 10.3 | 0.414 | 0 | 0.586 | 0.0372 |
| 21 | 3.10 | 0.203 | 0 | 0.797 | 0.0296 |
| 22 | 4.12 | 0.334 | 0 | 0.666 | 0.0214 |
| 23 | 1.11 | 0.0812 | 0 | 0.919 | 0.0176 |
| 24 | 0.362 | 0.0249 | 0 | 0.975 | 0.0186 |
| 25 | 0.574 | 0.0231 | 0 | 0.977 | 0.0260 |
| 26 | 0.698 | 0.0285 | 0 | 0.971 | 0.0350 |
| 27 | 0.583 | 0.0107 | 0 | 0.989 | 0.127 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (64.0): [21, 22, 23, 24, 25, 26, 27]
- layers keeping over three times the uniform count (64.0): [1]
- the mask needs a scale of 0.917 on its selection numbers to keep exactly K
- the probe took 4.50 of 4.63 seconds, over the 10% allowed
