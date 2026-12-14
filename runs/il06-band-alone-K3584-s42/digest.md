# Digest: il06-band-alone-K3584-s42

## a. Header

- run: il06-band-alone-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 2a9f98e8f9
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 0 steps; mask kind band; correction none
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

- reached the count: no (active_count 3062 against K 3584, -14.6%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 3.47 | 0.334 [+938.1%] | - | 0.284 [+1121.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 3.76 | 0.318 [+1080.6%] | - | 0.273 [+1278.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 4.65 | 0.318 [+1361.4%] | - | 0.273 [+1605.9%] |
| active_count, final step (neurons per token; nearer K is better) | 3062 | 3584 | - | 3581 |
| trained numbers (count) | 0 | 58748928 | - | 58834944 |
| training steps (count) | 0 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 4.65 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 4.65 | 3060 | 0.305 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 129 | 0.705 | 0 | 0.295 | 0.409 |
| 1 | 107 | 0.553 | 0 | 0.447 | 0.0616 |
| 2 | 122 | 0.629 | 0 | 0.371 | 0.0611 |
| 3 | 121 | 0.644 | 0 | 0.356 | 0.0529 |
| 4 | 127 | 0.717 | 0 | 0.283 | 0.0535 |
| 5 | 145 | 0.755 | 0 | 0.245 | 0.0486 |
| 6 | 151 | 0.814 | 0 | 0.186 | 0.0446 |
| 7 | 167 | 0.786 | 0 | 0.214 | 0.0372 |
| 8 | 181 | 0.803 | 0 | 0.197 | 0.0259 |
| 9 | 178 | 0.752 | 0 | 0.248 | 0.0251 |
| 10 | 164 | 0.655 | 0 | 0.345 | 0.0290 |
| 11 | 155 | 0.760 | 0 | 0.240 | 0.0240 |
| 12 | 158 | 0.758 | 0 | 0.242 | 0.0220 |
| 13 | 152 | 0.767 | 0 | 0.233 | 0.0171 |
| 14 | 143 | 0.762 | 0 | 0.238 | 0.0199 |
| 15 | 140 | 0.705 | 0 | 0.295 | 0.0214 |
| 16 | 130 | 0.737 | 0 | 0.263 | 0.0531 |
| 17 | 121 | 0.675 | 0 | 0.325 | 0.0249 |
| 18 | 98.9 | 0.681 | 0 | 0.319 | 0.0287 |
| 19 | 83.0 | 0.625 | 0 | 0.375 | 0.0393 |
| 20 | 64.5 | 0.528 | 0 | 0.472 | 0.0337 |
| 21 | 47.6 | 0.440 | 0 | 0.560 | 0.0302 |
| 22 | 34.0 | 0.332 | 0 | 0.668 | 0.0208 |
| 23 | 24.1 | 0.290 | 0 | 0.710 | 0.0149 |
| 24 | 23.8 | 0.243 | 0 | 0.757 | 0.0142 |
| 25 | 26.3 | 0.238 | 0 | 0.762 | 0.0165 |
| 26 | 32.5 | 0.291 | 0 | 0.709 | 0.0302 |
| 27 | 38.2 | 0.142 | 0 | 0.858 | 0.0884 |

## h. Anomalies

- layer 0 alone costs 0.409 nats, 13.5 times the median layer
- the mask needs a scale of 0.935 on its selection numbers to keep exactly K
- the probe took 5.18 of 5.35 seconds, over the 10% allowed
