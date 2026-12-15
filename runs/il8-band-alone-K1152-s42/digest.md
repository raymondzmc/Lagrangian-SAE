# Digest: il8-band-alone-K1152-s42

## a. Header

- run: il8-band-alone-K1152-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
- git commit: d6b16013d3
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- worse than top-k alone at this budget, as on Qwen3-0.6B

## c. Health flags

- reached the count: no (active_count 7930 against K 1152, +588.3%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 6.85 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 8.08 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 7.23 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7930 | - | - | - |
| trained numbers (count) | 0 | - | - | - |
| training steps (count) | 0 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 7.23 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 7.23 | 7930 | 0.0490 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 29.7 | 0.496 | 0 | 0.504 | 0.946 |
| 1 | 2310 | 0.193 | 0 | 0.807 | 0.0133 |
| 2 | 2240 | 0.172 | 0 | 0.828 | 0.0198 |
| 3 | 635 | 0.135 | 0 | 0.865 | 0.0219 |
| 4 | 999 | 0.208 | 0 | 0.792 | 0.0284 |
| 5 | 16.3 | 0.275 | 0 | 0.725 | 0.0343 |
| 6 | 2.90 | 0.176 | 0 | 0.824 | 0.0409 |
| 7 | 6.76 | 0.467 | 0 | 0.533 | 0.0283 |
| 8 | 32.1 | 0.792 | 0 | 0.208 | 0.0397 |
| 9 | 58.9 | 0.862 | 0 | 0.138 | 0.0426 |
| 10 | 108 | 0.744 | 0 | 0.256 | 0.0486 |
| 11 | 111 | 0.747 | 0 | 0.253 | 0.0384 |
| 12 | 109 | 0.686 | 0 | 0.314 | 0.0410 |
| 13 | 104 | 0.749 | 0 | 0.251 | 0.0331 |
| 14 | 104 | 0.734 | 0 | 0.266 | 0.0314 |
| 15 | 108 | 0.771 | 0 | 0.229 | 0.0333 |
| 16 | 163 | 0.678 | 0 | 0.322 | 0.0262 |
| 17 | 146 | 0.746 | 0 | 0.254 | 0.0254 |
| 18 | 140 | 0.790 | 0 | 0.210 | 0.0306 |
| 19 | 126 | 0.654 | 0 | 0.346 | 0.0233 |
| 20 | 94.5 | 0.721 | 0 | 0.279 | 0.0233 |
| 21 | 72.5 | 0.801 | 0 | 0.199 | 0.0345 |
| 22 | 78.7 | 0.653 | 0 | 0.347 | 0.0396 |
| 23 | 44.4 | 0.492 | 0 | 0.508 | 0.0439 |
| 24 | 20.3 | 0.319 | 0 | 0.681 | 0.0322 |
| 25 | 10.1 | 0.317 | 0 | 0.683 | 0.0322 |
| 26 | 6.66 | 0.249 | 0 | 0.751 | 0.0256 |
| 27 | 6.05 | 0.313 | 0 | 0.687 | 0.0298 |
| 28 | 6.82 | 0.252 | 0 | 0.748 | 0.0318 |
| 29 | 1.68 | 0.137 | 0 | 0.863 | 0.0299 |
| 30 | 1.17 | 0.0833 | 0 | 0.917 | 0.0303 |
| 31 | 1.43 | 0.187 | 0 | 0.813 | 0.0301 |
| 32 | 3.50 | 0.183 | 0 | 0.817 | 0.0335 |
| 33 | 3.96 | 0.203 | 0 | 0.797 | 0.0314 |
| 34 | 7.11 | 0.114 | 0 | 0.886 | 0.0422 |
| 35 | 20.1 | 0.449 | 0 | 0.551 | 0.166 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (32.0): [6, 29, 30, 31]
- layers keeping over three times the uniform count (32.0): [1, 2, 3, 4, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
- layer 0 alone costs 0.946 nats, 29.4 times the median layer
- the mask needs a scale of 1.38 on its selection numbers to keep exactly K
- the probe took 4.24 of 4.32 seconds, over the 10% allowed
