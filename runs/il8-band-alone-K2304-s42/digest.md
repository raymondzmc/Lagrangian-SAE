# Digest: il8-band-alone-K2304-s42

## a. Header

- run: il8-band-alone-K2304-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- worse than top-k alone at this budget, as on Qwen3-0.6B

## c. Health flags

- reached the count: no (active_count 8076 against K 2304, +250.5%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 6.62 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.19 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 7.20 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 8076 | - | - | - |
| trained numbers (count) | 0 | - | - | - |
| training steps (count) | 0 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 7.20 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 7.20 | 8080 | 0.0698 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 59.1 | 0.520 | 0 | 0.480 | 0.562 |
| 1 | 2310 | 0.238 | 0 | 0.762 | 0.0108 |
| 2 | 2220 | 0.225 | 0 | 0.775 | 0.0173 |
| 3 | 627 | 0.188 | 0 | 0.812 | 0.0173 |
| 4 | 989 | 0.192 | 0 | 0.808 | 0.0234 |
| 5 | 20.8 | 0.275 | 0 | 0.725 | 0.0296 |
| 6 | 4.66 | 0.215 | 0 | 0.785 | 0.0378 |
| 7 | 6.78 | 0.417 | 0 | 0.583 | 0.0256 |
| 8 | 29.6 | 0.675 | 0 | 0.325 | 0.0329 |
| 9 | 79.6 | 0.811 | 0 | 0.189 | 0.0370 |
| 10 | 101 | 0.686 | 0 | 0.314 | 0.0395 |
| 11 | 141 | 0.722 | 0 | 0.278 | 0.0343 |
| 12 | 118 | 0.669 | 0 | 0.331 | 0.0351 |
| 13 | 134 | 0.734 | 0 | 0.266 | 0.0315 |
| 14 | 128 | 0.721 | 0 | 0.279 | 0.0274 |
| 15 | 126 | 0.753 | 0 | 0.247 | 0.0305 |
| 16 | 174 | 0.643 | 0 | 0.357 | 0.0227 |
| 17 | 152 | 0.720 | 0 | 0.280 | 0.0237 |
| 18 | 154 | 0.761 | 0 | 0.239 | 0.0256 |
| 19 | 136 | 0.614 | 0 | 0.386 | 0.0204 |
| 20 | 103 | 0.671 | 0 | 0.329 | 0.0211 |
| 21 | 85.1 | 0.771 | 0 | 0.229 | 0.0281 |
| 22 | 91.9 | 0.632 | 0 | 0.368 | 0.0285 |
| 23 | 47.5 | 0.469 | 0 | 0.531 | 0.0368 |
| 24 | 18.4 | 0.313 | 0 | 0.687 | 0.0250 |
| 25 | 7.47 | 0.323 | 0 | 0.677 | 0.0267 |
| 26 | 2.99 | 0.198 | 0 | 0.802 | 0.0209 |
| 27 | 2.01 | 0.186 | 0 | 0.814 | 0.0221 |
| 28 | 1.60 | 0.124 | 0 | 0.876 | 0.0254 |
| 29 | 1.19 | 0.133 | 0 | 0.867 | 0.0224 |
| 30 | 0.156 | 0.0153 | 0 | 0.985 | 0.0243 |
| 31 | 0.471 | 0.0853 | 0 | 0.915 | 0.0204 |
| 32 | 0.195 | 0.0286 | 0 | 0.971 | 0.0287 |
| 33 | 0.147 | 0.0306 | 0 | 0.969 | 0.0231 |
| 34 | 0.317 | 0.0262 | 0 | 0.974 | 0.0312 |
| 35 | 0.223 | 0.00768 | 0 | 0.992 | 0.142 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (64.0): [6, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
- layers keeping over three times the uniform count (64.0): [1, 2, 3, 4]
- layer 0 alone costs 0.562 nats, 21.0 times the median layer
- the mask needs a scale of 1.33 on its selection numbers to keep exactly K
- the probe took 4.11 of 4.16 seconds, over the 10% allowed
