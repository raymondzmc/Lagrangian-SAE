# Digest: il8-band-alone-K4608-s42

## a. Header

- run: il8-band-alone-K4608-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 0 steps; mask kind band; correction none
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, as published: nothing trained, no correction
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- worse than top-k alone at this budget, as on Qwen3-0.6B

## c. Health flags

- reached the count: no (active_count 9261 against K 4608, +101.0%)
- NaN or spike: no (0 non-finite values, 0 of 0 windows with a spike)
- still improving at the end: not measured
- train-validation gap: not measured

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 6.47 | - | - | 0.542 [+1094.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.03 | - | - | 0.488 [+1339.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 7.00 | - | - | 0.478 [+1363.4%] |
| active_count, final step (neurons per token; nearer K is better) | 9261 | - | - | 4568 |
| trained numbers (count) | 0 | - | - | 1208549376 |
| training steps (count) | 0 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: best validation_kl on the probe batch: 7.00 nats
- step 0: active_count never settles within 1% of K

## f. Trajectory

| step | validation_kl | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|
| 0 | 7.00 | 9260 | 0.110 | 0 |

Units: validation_kl (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl |
|---|---|---|---|---|---|
| 0 | 118 | 0.541 | 0 | 0.459 | 0.283 |
| 1 | 2320 | 0.291 | 0 | 0.709 | 0.00909 |
| 2 | 2220 | 0.290 | 0 | 0.710 | 0.0138 |
| 3 | 624 | 0.244 | 0 | 0.756 | 0.0126 |
| 4 | 969 | 0.191 | 0 | 0.809 | 0.0191 |
| 5 | 31.4 | 0.285 | 0 | 0.715 | 0.0277 |
| 6 | 10.2 | 0.270 | 0 | 0.730 | 0.0343 |
| 7 | 12.8 | 0.442 | 0 | 0.558 | 0.0222 |
| 8 | 52.6 | 0.690 | 0 | 0.310 | 0.0281 |
| 9 | 138 | 0.816 | 0 | 0.184 | 0.0326 |
| 10 | 172 | 0.704 | 0 | 0.296 | 0.0355 |
| 11 | 234 | 0.730 | 0 | 0.270 | 0.0305 |
| 12 | 201 | 0.681 | 0 | 0.319 | 0.0291 |
| 13 | 217 | 0.749 | 0 | 0.251 | 0.0266 |
| 14 | 206 | 0.735 | 0 | 0.265 | 0.0253 |
| 15 | 201 | 0.769 | 0 | 0.231 | 0.0264 |
| 16 | 267 | 0.662 | 0 | 0.338 | 0.0212 |
| 17 | 225 | 0.725 | 0 | 0.275 | 0.0211 |
| 18 | 226 | 0.768 | 0 | 0.232 | 0.0236 |
| 19 | 200 | 0.626 | 0 | 0.374 | 0.0175 |
| 20 | 164 | 0.688 | 0 | 0.312 | 0.0173 |
| 21 | 139 | 0.788 | 0 | 0.212 | 0.0224 |
| 22 | 156 | 0.661 | 0 | 0.339 | 0.0235 |
| 23 | 84.8 | 0.509 | 0 | 0.491 | 0.0293 |
| 24 | 34.7 | 0.339 | 0 | 0.661 | 0.0195 |
| 25 | 15.7 | 0.372 | 0 | 0.628 | 0.0234 |
| 26 | 6.78 | 0.246 | 0 | 0.754 | 0.0156 |
| 27 | 4.40 | 0.189 | 0 | 0.811 | 0.0161 |
| 28 | 5.38 | 0.229 | 0 | 0.771 | 0.0193 |
| 29 | 2.07 | 0.126 | 0 | 0.874 | 0.0155 |
| 30 | 1.06 | 0.0714 | 0 | 0.929 | 0.0151 |
| 31 | 0.958 | 0.101 | 0 | 0.899 | 0.0150 |
| 32 | 0.525 | 0.0478 | 0 | 0.952 | 0.0211 |
| 33 | 0.485 | 0.0423 | 0 | 0.958 | 0.0169 |
| 34 | 0.884 | 0.0239 | 0 | 0.976 | 0.0247 |
| 35 | 0.545 | 0.0149 | 0 | 0.985 | 0.115 |

## h. Anomalies

- layers keeping under a tenth of the uniform count (128): [6, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35]
- layers keeping over three times the uniform count (128): [1, 2, 3, 4]
- layer 0 alone costs 0.283 nats, 12.6 times the median layer
- the mask needs a scale of 1.18 on its selection numbers to keep exactly K
- the probe took 4.13 of 4.19 seconds, over the 10% allowed
