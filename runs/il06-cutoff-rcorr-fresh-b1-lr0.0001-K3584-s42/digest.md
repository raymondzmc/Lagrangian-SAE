# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64; the correction at 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 128 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.3339) and the kept form (0.2898 at kernel width 0.2)
- 1e-4 is the best of the three rates, as for the other two arms
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 5230 against K 3584, +45.9%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.35% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.250 against train_kl_window_mean 0.259 over the last 10% of steps (-3.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.308 | 0.334 [-7.9%] | - | 0.290 [+6.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.285 | 0.318 [-10.4%] | - | 0.274 [+4.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.250 | 0.318 [-21.3%] | - | 0.277 [-9.6%] |
| active_count, final step (neurons per token; nearer K is better) | 5230 | 3584 | - | 3541 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 360: spike: one training batch at 1.20 nats against a mean of 0.432 before it
- step 850: spike: one training batch at 1.42 nats against a mean of 0.412 before it
- step 950: spike: one training batch at 1.38 nats against a mean of 0.458 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4350: best validation_kl on the probe batch: 0.248 nats
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.182 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.47 | 1.22 | 4280 | 0.722 | 0.163 | 0.00317 |
| 20 | 0.863 | 0.885 | 4320 | 0.724 | 0.389 | 0.00695 |
| 40 | 0.560 | 0.610 | 4420 | 0.726 | 0.802 | 0.0119 |
| 60 | 0.492 | 0.517 | 4410 | 0.725 | 1.19 | 0.0144 |
| 120 | 0.442 | 0.468 | 4590 | 0.708 | 2.71 | 0.0206 |
| 220 | 0.433 | 0.430 | 4740 | 0.696 | 4.51 | 0.0261 |
| 420 | 0.423 | 0.430 | 5250 | 0.653 | 7.31 | 0.0340 |
| 800 | 0.388 | 0.412 | 5450 | 0.631 | 10.4 | 0.0418 |
| 1450 | 0.353 | 0.376 | 5630 | 0.612 | 13.6 | 0.0493 |
| 2700 | 0.310 | 0.316 | 5540 | 0.619 | 16.0 | 0.0551 |
| 5000 | 0.250 | 0.260 | 5230 | 0.641 | 16.6 | 0.0570 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.496 | 0.308 | 0.196 | 0.0819 | 2.47 | 1.97 |
| 1 | 156 | 0.456 | 0.293 | 0.251 | 0.0723 | 3.13 | 2.43 |
| 2 | 153 | 0.490 | 0.285 | 0.225 | 0.0680 | 3.26 | 2.58 |
| 3 | 156 | 0.561 | 0.244 | 0.195 | 0.0568 | 3.29 | 2.69 |
| 4 | 168 | 0.618 | 0.244 | 0.138 | 0.0580 | 3.24 | 2.74 |
| 5 | 171 | 0.624 | 0.242 | 0.134 | 0.0519 | 3.24 | 2.70 |
| 6 | 173 | 0.670 | 0.235 | 0.0958 | 0.0476 | 3.39 | 2.77 |
| 7 | 154 | 0.662 | 0.219 | 0.119 | 0.0361 | 3.34 | 2.79 |
| 8 | 155 | 0.659 | 0.220 | 0.121 | 0.0301 | 3.39 | 2.77 |
| 9 | 154 | 0.652 | 0.200 | 0.148 | 0.0266 | 3.23 | 2.78 |
| 10 | 162 | 0.610 | 0.183 | 0.208 | 0.0299 | 3.15 | 2.81 |
| 11 | 167 | 0.674 | 0.181 | 0.144 | 0.0240 | 3.22 | 2.80 |
| 12 | 179 | 0.670 | 0.174 | 0.155 | 0.0224 | 3.24 | 2.80 |
| 13 | 180 | 0.678 | 0.176 | 0.146 | 0.0186 | 3.24 | 2.84 |
| 14 | 188 | 0.690 | 0.162 | 0.148 | 0.0205 | 3.21 | 2.89 |
| 15 | 182 | 0.656 | 0.150 | 0.194 | 0.0248 | 3.19 | 2.98 |
| 16 | 178 | 0.734 | 0.112 | 0.154 | 0.0302 | 3.06 | 3.09 |
| 17 | 183 | 0.724 | 0.0978 | 0.178 | 0.0198 | 3.23 | 3.12 |
| 18 | 182 | 0.730 | 0.0914 | 0.178 | 0.0201 | 3.22 | 3.22 |
| 19 | 179 | 0.731 | 0.0694 | 0.199 | 0.0248 | 3.11 | 3.31 |
| 20 | 184 | 0.702 | 0.0562 | 0.242 | 0.0174 | 3.03 | 3.31 |
| 21 | 197 | 0.683 | 0.0394 | 0.278 | 0.0140 | 2.96 | 3.27 |
| 22 | 227 | 0.646 | 0.0341 | 0.320 | 0.00840 | 3.01 | 3.19 |
| 23 | 245 | 0.666 | 0.0312 | 0.303 | 0.00687 | 3.12 | 3.15 |
| 24 | 262 | 0.613 | 0.0242 | 0.363 | 0.00583 | 3.12 | 3.16 |
| 25 | 277 | 0.638 | 0.0256 | 0.336 | 0.00627 | 3.14 | 3.24 |
| 26 | 276 | 0.644 | 0.0240 | 0.332 | 0.0117 | 2.95 | 3.30 |
| 27 | 216 | 0.418 | 0.0105 | 0.571 | 0.0245 | 2.27 | 3.20 |

## h. Anomalies

- the mask needs a scale of 1.29 on its selection numbers to keep exactly K
