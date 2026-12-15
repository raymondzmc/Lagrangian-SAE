# Digest: il17-band-alone-K7168-s42

## a. Header

- run: il17-band-alone-K7168-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 50500323af
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 42; 0 steps; mask kind band; correction none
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

- reached the count: no (active_count 4500 against K 7168, -37.2%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 4.14 | 0.295 [+1301.3%] | - | 0.258 [+1502.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 4.47 | 0.273 [+1536.8%] | - | 0.248 [+1702.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 5.62 | 0.273 [+1957.4%] | - | 0.249 [+2159.7%] |
| active_count, final step (neurons per token; nearer K is better) | 4500 | 7168 | - | 7043 |
| trained numbers (count) | 0 | 234938368 | - | 235110400 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 5.62 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 5.62 | 4500 | 0.269 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 239 | 0.714 | 0 | 0.286 | 0.0837 |
| 1 | 359 | 0.474 | 0 | 0.526 | 0.0536 |
| 2 | 156 | 0.636 | 0 | 0.364 | 0.0367 |
| 3 | 160 | 0.510 | 0 | 0.490 | 0.0374 |
| 4 | 177 | 0.660 | 0 | 0.340 | 0.0438 |
| 5 | 226 | 0.754 | 0 | 0.246 | 0.0418 |
| 6 | 219 | 0.778 | 0 | 0.222 | 0.0380 |
| 7 | 265 | 0.771 | 0 | 0.229 | 0.0352 |
| 8 | 289 | 0.795 | 0 | 0.205 | 0.0272 |
| 9 | 306 | 0.722 | 0 | 0.278 | 0.0237 |
| 10 | 285 | 0.579 | 0 | 0.421 | 0.0273 |
| 11 | 268 | 0.740 | 0 | 0.260 | 0.0219 |
| 12 | 239 | 0.772 | 0 | 0.228 | 0.0204 |
| 13 | 228 | 0.775 | 0 | 0.225 | 0.0165 |
| 14 | 217 | 0.798 | 0 | 0.202 | 0.0155 |
| 15 | 202 | 0.742 | 0 | 0.258 | 0.0165 |
| 16 | 174 | 0.744 | 0 | 0.256 | 0.0545 |
| 17 | 146 | 0.641 | 0 | 0.359 | 0.0183 |
| 18 | 103 | 0.617 | 0 | 0.383 | 0.0184 |
| 19 | 73.1 | 0.565 | 0 | 0.435 | 0.0293 |
| 20 | 49.2 | 0.455 | 0 | 0.545 | 0.0172 |
| 21 | 31.2 | 0.395 | 0 | 0.605 | 0.0136 |
| 22 | 21.8 | 0.341 | 0 | 0.659 | 0.00942 |
| 23 | 12.6 | 0.212 | 0 | 0.788 | 0.00724 |
| 24 | 10.2 | 0.140 | 0 | 0.860 | 0.00751 |
| 25 | 12.4 | 0.128 | 0 | 0.872 | 0.0105 |
| 26 | 15.1 | 0.0982 | 0 | 0.902 | 0.0153 |
| 27 | 16.5 | 0.0944 | 0 | 0.906 | 0.0662 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (256): [22, 23, 24, 25, 26, 27]
- the mask needs a scale of 0.848 on its selection numbers to keep exactly K
- the probe took 4.40 of 4.44 seconds, over the 10% allowed
