# Digest: il8-band-alone-K9216-s42

## a. Header

- run: il8-band-alone-K9216-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- worse than top-k alone at this budget, as on Qwen3-0.6B

## c. Health flags

- reached the count: no (active_count 10923 against K 9216, +18.5%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 6.13 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.82 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 6.76 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 10923 | - | - | - |
| trained numbers (count) | 0 | - | - | - |
| training steps (count) | 0 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 6.76 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 6.76 | 10900 | 0.162 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 237 | 0.560 | 0 | 0.440 | 0.142 |
| 1 | 2380 | 0.337 | 0 | 0.663 | 0.00741 |
| 2 | 2290 | 0.355 | 0 | 0.645 | 0.0110 |
| 3 | 626 | 0.320 | 0 | 0.680 | 0.00954 |
| 4 | 939 | 0.204 | 0 | 0.796 | 0.0135 |
| 5 | 53.5 | 0.303 | 0 | 0.697 | 0.0214 |
| 6 | 27.3 | 0.301 | 0 | 0.699 | 0.0294 |
| 7 | 29.7 | 0.494 | 0 | 0.506 | 0.0176 |
| 8 | 90.9 | 0.707 | 0 | 0.293 | 0.0203 |
| 9 | 216 | 0.804 | 0 | 0.196 | 0.0273 |
| 10 | 274 | 0.718 | 0 | 0.282 | 0.0293 |
| 11 | 345 | 0.734 | 0 | 0.266 | 0.0252 |
| 12 | 269 | 0.675 | 0 | 0.325 | 0.0254 |
| 13 | 292 | 0.746 | 0 | 0.254 | 0.0229 |
| 14 | 280 | 0.737 | 0 | 0.263 | 0.0211 |
| 15 | 286 | 0.774 | 0 | 0.226 | 0.0229 |
| 16 | 356 | 0.662 | 0 | 0.338 | 0.0183 |
| 17 | 322 | 0.731 | 0 | 0.269 | 0.0219 |
| 18 | 325 | 0.775 | 0 | 0.225 | 0.0219 |
| 19 | 290 | 0.636 | 0 | 0.364 | 0.0147 |
| 20 | 253 | 0.699 | 0 | 0.301 | 0.0156 |
| 21 | 220 | 0.801 | 0 | 0.199 | 0.0183 |
| 22 | 228 | 0.669 | 0 | 0.331 | 0.0184 |
| 23 | 139 | 0.521 | 0 | 0.479 | 0.0219 |
| 24 | 63.2 | 0.370 | 0 | 0.630 | 0.0165 |
| 25 | 30.9 | 0.412 | 0 | 0.588 | 0.0140 |
| 26 | 14.9 | 0.291 | 0 | 0.709 | 0.0120 |
| 27 | 9.48 | 0.240 | 0 | 0.760 | 0.0126 |
| 28 | 12.3 | 0.317 | 0 | 0.683 | 0.0138 |
| 29 | 5.11 | 0.130 | 0 | 0.870 | 0.0131 |
| 30 | 4.27 | 0.136 | 0 | 0.864 | 0.0101 |
| 31 | 3.63 | 0.156 | 0 | 0.844 | 0.0101 |
| 32 | 3.37 | 0.123 | 0 | 0.877 | 0.0104 |
| 33 | 3.24 | 0.106 | 0 | 0.894 | 0.0131 |
| 34 | 5.75 | 0.0460 | 0 | 0.954 | 0.0185 |
| 35 | 3.23 | 0.0289 | 0 | 0.971 | 0.0872 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (256): [26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
- layers keeping over three times the uniform count (256): [1, 2, 4]
- layer 0 alone costs 0.142 nats, 7.74 times the median layer
- the mask needs a scale of 1.07 on its selection numbers to keep exactly K
- the probe took 4.06 of 4.10 seconds, over the 10% allowed
