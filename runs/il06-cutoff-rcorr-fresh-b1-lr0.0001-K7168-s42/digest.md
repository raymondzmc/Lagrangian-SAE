# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K7168-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K7168-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 256 neurons a layer on average (K = 7,168) in place of 64; the correction at 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 7168.0
  - trainable.mask.initial_active: 1792.0 -> 7168.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 256 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.2612) and the kept form (0.2260 at kernel width 0.2)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 9622 against K 7168, +34.2%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.18% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.212 against train_kl_window_mean 0.211 over the last 10% of steps (+0.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.242 | 0.261 [-7.2%] | - | 0.226 [+7.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.234 | 0.247 [-4.9%] | - | 0.208 [+12.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.210 | 0.247 [-14.9%] | - | 0.207 [+1.2%] |
| active_count, final step (neurons per token; nearer K is better) | 9622 | 7168 | - | 7100 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 360: spike: one training batch at 0.985 nats against a mean of 0.342 before it
- step 390: spike: one training batch at 0.910 nats against a mean of 0.327 before it
- step 1250: spike: one training batch at 1.41 nats against a mean of 0.335 before it
- step 1350: output_share_from_bypass at 90% of its final value
- step 1700: bypass matrix at 90% of its final norm
- step 1750: re-mixing matrix at 90% of its final change
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.210 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.159 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.749 | - | 7130 | 0.799 | 0 | 0 |
| 10 | 0.545 | 0.664 | 7650 | 0.796 | 0.148 | 0.00277 |
| 20 | 0.444 | 0.537 | 7720 | 0.796 | 0.342 | 0.00558 |
| 40 | 0.365 | 0.401 | 7950 | 0.792 | 0.746 | 0.00962 |
| 60 | 0.336 | 0.349 | 8010 | 0.790 | 1.18 | 0.0119 |
| 120 | 0.324 | 0.347 | 8460 | 0.775 | 2.87 | 0.0187 |
| 220 | 0.330 | 0.335 | 8860 | 0.758 | 4.85 | 0.0246 |
| 420 | 0.419 | 0.419 | 9620 | 0.720 | 8.01 | 0.0358 |
| 800 | 0.330 | 0.368 | 9890 | 0.699 | 11.2 | 0.0419 |
| 1450 | 0.325 | 0.332 | 10200 | 0.683 | 14.3 | 0.0495 |
| 2700 | 0.269 | 0.273 | 9990 | 0.689 | 16.4 | 0.0540 |
| 5000 | 0.210 | 0.212 | 9620 | 0.707 | 16.7 | 0.0546 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.475 | 0.347 | 0.177 | 0.0946 | 3.09 | 2.50 |
| 1 | 303 | 0.470 | 0.299 | 0.230 | 0.0675 | 3.30 | 2.58 |
| 2 | 300 | 0.615 | 0.216 | 0.169 | 0.0638 | 3.39 | 2.64 |
| 3 | 307 | 0.577 | 0.237 | 0.186 | 0.0540 | 3.40 | 2.74 |
| 4 | 319 | 0.627 | 0.241 | 0.132 | 0.0500 | 3.29 | 2.81 |
| 5 | 328 | 0.635 | 0.239 | 0.126 | 0.0476 | 3.30 | 2.77 |
| 6 | 330 | 0.682 | 0.226 | 0.0921 | 0.0396 | 3.46 | 2.86 |
| 7 | 302 | 0.667 | 0.217 | 0.116 | 0.0303 | 3.42 | 2.89 |
| 8 | 309 | 0.670 | 0.214 | 0.116 | 0.0248 | 3.45 | 2.89 |
| 9 | 310 | 0.661 | 0.197 | 0.141 | 0.0232 | 3.32 | 2.92 |
| 10 | 329 | 0.631 | 0.175 | 0.195 | 0.0247 | 3.22 | 2.92 |
| 11 | 345 | 0.696 | 0.169 | 0.136 | 0.0181 | 3.26 | 2.90 |
| 12 | 363 | 0.690 | 0.163 | 0.147 | 0.0171 | 3.25 | 2.90 |
| 13 | 364 | 0.698 | 0.165 | 0.137 | 0.0143 | 3.26 | 2.93 |
| 14 | 374 | 0.707 | 0.153 | 0.140 | 0.0154 | 3.21 | 2.96 |
| 15 | 365 | 0.679 | 0.136 | 0.185 | 0.0179 | 3.17 | 3.03 |
| 16 | 349 | 0.752 | 0.102 | 0.146 | 0.0201 | 3.01 | 3.08 |
| 17 | 350 | 0.739 | 0.0917 | 0.169 | 0.0141 | 3.15 | 3.12 |
| 18 | 344 | 0.747 | 0.0831 | 0.170 | 0.0132 | 3.13 | 3.17 |
| 19 | 336 | 0.749 | 0.0625 | 0.189 | 0.0150 | 3.00 | 3.22 |
| 20 | 340 | 0.715 | 0.0512 | 0.234 | 0.0108 | 2.89 | 3.21 |
| 21 | 350 | 0.691 | 0.0344 | 0.274 | 0.00857 | 2.84 | 3.14 |
| 22 | 380 | 0.651 | 0.0301 | 0.319 | 0.00607 | 2.88 | 3.06 |
| 23 | 395 | 0.669 | 0.0283 | 0.302 | 0.00472 | 3.01 | 3.04 |
| 24 | 406 | 0.618 | 0.0226 | 0.359 | 0.00456 | 3.03 | 3.06 |
| 25 | 408 | 0.646 | 0.0243 | 0.329 | 0.00452 | 3.03 | 3.13 |
| 26 | 397 | 0.652 | 0.0241 | 0.324 | 0.0102 | 2.85 | 3.20 |
| 27 | 362 | 0.416 | 0.0105 | 0.573 | 0.0273 | 2.29 | 3.06 |

## h. Anomalies

- layer 0 alone costs 0.0946 nats, 5.22 times the median layer
- the mask needs a scale of 1.23 on its selection numbers to keep exactly K
