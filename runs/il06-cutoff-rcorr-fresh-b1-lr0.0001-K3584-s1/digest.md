# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s1

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s1
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

The cut-off baseline's second and third seed at 128 a layer, at 1e-4 (the rate both other arms use on this model; if the grid on seed 42 picks another rate for this arm, these two are run again at it).

**Predictions**

- within 3% of seed 42
- between this seed's top-k with the correction and the kept form

## c. Health flags

- reached the count: no (active_count 5119 against K 3584, +42.8%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.39% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.254 against train_kl_window_mean 0.262 over the last 10% of steps (-3.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.305 | 0.330 [-7.7%] | - | 0.291 [+4.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.298 | 0.320 [-6.9%] | - | 0.286 [+4.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.254 | 0.320 [-20.6%] | - | 0.287 [-11.2%] |
| active_count, final step (neurons per token; nearer K is better) | 5119 | 3584 | - | 3559 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1400: spike: one training batch at 1.01 nats against a mean of 0.366 before it
- step 1500: spike: one training batch at 1.22 nats against a mean of 0.427 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 1950: spike: one training batch at 0.948 nats against a mean of 0.357 before it
- step 2000: re-mixing matrix at 90% of its final change
- step 2000: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.250 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.193 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.93 | - | 3700 | 0.749 | 0 | 0 |
| 10 | 1.42 | 1.26 | 4190 | 0.733 | 0.150 | 0.00296 |
| 20 | 0.761 | 0.905 | 4150 | 0.743 | 0.365 | 0.00656 |
| 40 | 0.567 | 0.601 | 4360 | 0.730 | 0.756 | 0.0115 |
| 60 | 0.509 | 0.529 | 4380 | 0.729 | 1.11 | 0.0138 |
| 120 | 0.478 | 0.474 | 4450 | 0.722 | 2.68 | 0.0203 |
| 220 | 0.420 | 0.440 | 4740 | 0.697 | 4.38 | 0.0251 |
| 420 | 0.422 | 0.452 | 5130 | 0.664 | 7.01 | 0.0329 |
| 800 | 0.397 | 0.414 | 5370 | 0.640 | 10.2 | 0.0410 |
| 1450 | 0.375 | 0.427 | 5490 | 0.627 | 13.1 | 0.0478 |
| 2700 | 0.302 | 0.302 | 5450 | 0.626 | 15.7 | 0.0538 |
| 5000 | 0.254 | 0.265 | 5120 | 0.651 | 16.3 | 0.0556 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.494 | 0.312 | 0.194 | 0.0788 | 2.49 | 2.00 |
| 1 | 153 | 0.464 | 0.279 | 0.257 | 0.0691 | 2.99 | 2.33 |
| 2 | 149 | 0.489 | 0.272 | 0.239 | 0.0666 | 3.22 | 2.50 |
| 3 | 151 | 0.563 | 0.240 | 0.196 | 0.0583 | 3.21 | 2.62 |
| 4 | 164 | 0.616 | 0.244 | 0.141 | 0.0573 | 3.19 | 2.66 |
| 5 | 166 | 0.625 | 0.239 | 0.136 | 0.0501 | 3.17 | 2.61 |
| 6 | 170 | 0.674 | 0.228 | 0.0980 | 0.0464 | 3.30 | 2.68 |
| 7 | 152 | 0.665 | 0.216 | 0.120 | 0.0353 | 3.25 | 2.70 |
| 8 | 154 | 0.665 | 0.215 | 0.120 | 0.0284 | 3.30 | 2.68 |
| 9 | 153 | 0.655 | 0.195 | 0.151 | 0.0262 | 3.15 | 2.70 |
| 10 | 160 | 0.610 | 0.180 | 0.211 | 0.0299 | 3.08 | 2.72 |
| 11 | 166 | 0.677 | 0.177 | 0.145 | 0.0240 | 3.12 | 2.72 |
| 12 | 176 | 0.669 | 0.171 | 0.160 | 0.0223 | 3.14 | 2.73 |
| 13 | 176 | 0.679 | 0.172 | 0.149 | 0.0186 | 3.15 | 2.77 |
| 14 | 183 | 0.692 | 0.159 | 0.149 | 0.0200 | 3.07 | 2.79 |
| 15 | 179 | 0.656 | 0.147 | 0.197 | 0.0239 | 3.06 | 2.89 |
| 16 | 173 | 0.734 | 0.110 | 0.156 | 0.0297 | 2.98 | 3.02 |
| 17 | 181 | 0.724 | 0.0963 | 0.180 | 0.0194 | 3.19 | 3.05 |
| 18 | 180 | 0.732 | 0.0892 | 0.179 | 0.0197 | 3.16 | 3.13 |
| 19 | 177 | 0.732 | 0.0684 | 0.200 | 0.0246 | 3.08 | 3.24 |
| 20 | 183 | 0.700 | 0.0556 | 0.245 | 0.0173 | 3.01 | 3.26 |
| 21 | 194 | 0.682 | 0.0390 | 0.279 | 0.0137 | 2.95 | 3.22 |
| 22 | 221 | 0.641 | 0.0334 | 0.325 | 0.00864 | 3.01 | 3.16 |
| 23 | 237 | 0.666 | 0.0310 | 0.303 | 0.00713 | 3.11 | 3.12 |
| 24 | 253 | 0.613 | 0.0239 | 0.363 | 0.00629 | 3.11 | 3.13 |
| 25 | 268 | 0.641 | 0.0256 | 0.334 | 0.00642 | 3.13 | 3.21 |
| 26 | 265 | 0.643 | 0.0236 | 0.333 | 0.0117 | 2.94 | 3.28 |
| 27 | 208 | 0.420 | 0.0104 | 0.570 | 0.0248 | 2.26 | 3.18 |

## h. Anomalies

- the mask needs a scale of 1.27 on its selection numbers to keep exactly K
