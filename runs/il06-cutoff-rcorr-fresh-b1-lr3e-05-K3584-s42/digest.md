# Digest: il06-cutoff-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64; the correction's rate is 3e-05 in place of 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - optim.lr: 0.0001 -> 3e-05
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 128 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.3339) and the kept form (0.2898 at kernel width 0.2)
- 1e-4 is the best of the three rates, as for the other two arms (this run is worse than the run at 1e-4)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 4386 against K 3584, +22.4%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.24% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.266 against train_kl_window_mean 0.276 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.306 | 0.334 [-8.2%] | - | 0.290 [+5.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.295 | 0.318 [-7.4%] | - | 0.274 [+7.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.264 | 0.318 [-16.9%] | - | 0.277 [-4.6%] |
| active_count, final step (neurons per token; nearer K is better) | 4386 | 3584 | - | 3541 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2050: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4350: best validation_kl on the probe batch: 0.261 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.208 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.66 | 1.35 | 3950 | 0.745 | 0.0551 | 0.00122 |
| 20 | 1.38 | 1.06 | 4280 | 0.721 | 0.163 | 0.00331 |
| 40 | 0.750 | 0.772 | 4160 | 0.738 | 0.352 | 0.00682 |
| 60 | 0.587 | 0.614 | 4190 | 0.737 | 0.526 | 0.00931 |
| 120 | 0.486 | 0.503 | 4320 | 0.726 | 1.05 | 0.0136 |
| 220 | 0.438 | 0.439 | 4320 | 0.722 | 1.65 | 0.0170 |
| 420 | 0.387 | 0.393 | 4360 | 0.716 | 2.46 | 0.0206 |
| 800 | 0.356 | 0.367 | 4420 | 0.712 | 3.54 | 0.0248 |
| 1450 | 0.314 | 0.335 | 4470 | 0.704 | 4.76 | 0.0290 |
| 2700 | 0.288 | 0.302 | 4480 | 0.698 | 5.96 | 0.0333 |
| 5000 | 0.264 | 0.280 | 4390 | 0.698 | 6.43 | 0.0351 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.595 | 0.166 | 0.239 | 0.0542 | 0.785 | 0.722 |
| 1 | 139 | 0.496 | 0.169 | 0.335 | 0.0452 | 1.04 | 0.956 |
| 2 | 131 | 0.529 | 0.171 | 0.300 | 0.0521 | 1.11 | 1.03 |
| 3 | 134 | 0.587 | 0.145 | 0.268 | 0.0427 | 1.15 | 1.06 |
| 4 | 139 | 0.653 | 0.154 | 0.193 | 0.0448 | 1.18 | 1.08 |
| 5 | 137 | 0.668 | 0.155 | 0.177 | 0.0404 | 1.15 | 1.08 |
| 6 | 139 | 0.722 | 0.152 | 0.126 | 0.0400 | 1.22 | 1.12 |
| 7 | 126 | 0.705 | 0.143 | 0.152 | 0.0314 | 1.19 | 1.15 |
| 8 | 124 | 0.701 | 0.145 | 0.153 | 0.0247 | 1.24 | 1.16 |
| 9 | 121 | 0.679 | 0.133 | 0.188 | 0.0228 | 1.20 | 1.17 |
| 10 | 125 | 0.617 | 0.123 | 0.259 | 0.0234 | 1.18 | 1.21 |
| 11 | 123 | 0.695 | 0.123 | 0.182 | 0.0208 | 1.20 | 1.21 |
| 12 | 127 | 0.683 | 0.123 | 0.194 | 0.0194 | 1.21 | 1.22 |
| 13 | 130 | 0.692 | 0.123 | 0.185 | 0.0159 | 1.23 | 1.24 |
| 14 | 138 | 0.702 | 0.115 | 0.182 | 0.0160 | 1.24 | 1.27 |
| 15 | 135 | 0.656 | 0.113 | 0.231 | 0.0184 | 1.28 | 1.31 |
| 16 | 145 | 0.744 | 0.0809 | 0.175 | 0.0258 | 1.29 | 1.39 |
| 17 | 148 | 0.716 | 0.0719 | 0.212 | 0.0156 | 1.41 | 1.40 |
| 18 | 150 | 0.723 | 0.0664 | 0.211 | 0.0169 | 1.39 | 1.46 |
| 19 | 149 | 0.719 | 0.0482 | 0.233 | 0.0218 | 1.35 | 1.49 |
| 20 | 158 | 0.679 | 0.0383 | 0.283 | 0.0153 | 1.32 | 1.50 |
| 21 | 172 | 0.653 | 0.0269 | 0.320 | 0.0115 | 1.30 | 1.47 |
| 22 | 203 | 0.615 | 0.0221 | 0.363 | 0.00677 | 1.28 | 1.43 |
| 23 | 222 | 0.640 | 0.0199 | 0.340 | 0.00509 | 1.27 | 1.39 |
| 24 | 239 | 0.585 | 0.0147 | 0.400 | 0.00425 | 1.25 | 1.36 |
| 25 | 253 | 0.613 | 0.0143 | 0.373 | 0.00440 | 1.25 | 1.37 |
| 26 | 251 | 0.627 | 0.0113 | 0.362 | 0.00695 | 1.21 | 1.38 |
| 27 | 200 | 0.384 | 0.00398 | 0.612 | 0.00551 | 0.874 | 1.35 |

## h. Anomalies

- the mask needs a scale of 1.13 on its selection numbers to keep exactly K
