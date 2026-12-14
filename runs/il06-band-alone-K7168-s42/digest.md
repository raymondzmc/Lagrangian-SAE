# Digest: il06-band-alone-K7168-s42

## a. Header

- run: il06-band-alone-K7168-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: 2a9f98e8f9
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 0 steps; mask kind band; correction none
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

- reached the count: no (active_count 6071 against K 7168, -15.3%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.74 | 0.261 [+564.4%] | - | 0.227 [+664.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.67 | 0.247 [+578.7%] | - | 0.216 [+674.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 2.09 | 0.247 [+747.7%] | - | 0.215 [+873.5%] |
| active_count, final step (neurons per token; nearer K is better) | 6071 | 7168 | - | 7138 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 2.09 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 2.09 | 6070 | 0.383 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 257 | 0.721 | 0 | 0.279 | 0.0663 |
| 1 | 218 | 0.580 | 0 | 0.420 | 0.0428 |
| 2 | 242 | 0.652 | 0 | 0.348 | 0.0450 |
| 3 | 238 | 0.667 | 0 | 0.333 | 0.0403 |
| 4 | 253 | 0.740 | 0 | 0.260 | 0.0414 |
| 5 | 276 | 0.775 | 0 | 0.225 | 0.0336 |
| 6 | 278 | 0.829 | 0 | 0.171 | 0.0317 |
| 7 | 297 | 0.806 | 0 | 0.194 | 0.0262 |
| 8 | 309 | 0.813 | 0 | 0.187 | 0.0180 |
| 9 | 298 | 0.764 | 0 | 0.236 | 0.0172 |
| 10 | 283 | 0.679 | 0 | 0.321 | 0.0205 |
| 11 | 275 | 0.777 | 0 | 0.223 | 0.0173 |
| 12 | 277 | 0.771 | 0 | 0.229 | 0.0162 |
| 13 | 279 | 0.782 | 0 | 0.218 | 0.0127 |
| 14 | 272 | 0.781 | 0 | 0.219 | 0.0144 |
| 15 | 262 | 0.723 | 0 | 0.277 | 0.0159 |
| 16 | 253 | 0.768 | 0 | 0.232 | 0.0356 |
| 17 | 244 | 0.714 | 0 | 0.286 | 0.0163 |
| 18 | 220 | 0.722 | 0 | 0.278 | 0.0199 |
| 19 | 200 | 0.681 | 0 | 0.319 | 0.0265 |
| 20 | 182 | 0.608 | 0 | 0.392 | 0.0216 |
| 21 | 150 | 0.535 | 0 | 0.465 | 0.0197 |
| 22 | 121 | 0.443 | 0 | 0.557 | 0.0133 |
| 23 | 96.4 | 0.433 | 0 | 0.567 | 0.00919 |
| 24 | 80.6 | 0.351 | 0 | 0.649 | 0.00843 |
| 25 | 69.4 | 0.349 | 0 | 0.651 | 0.0101 |
| 26 | 66.1 | 0.368 | 0 | 0.632 | 0.0191 |
| 27 | 74.2 | 0.149 | 0 | 0.851 | 0.0559 |

## h. Anomalies

- the mask needs a scale of 0.937 on its selection numbers to keep exactly K
- the probe took 4.84 of 5.01 seconds, over the 10% allowed
