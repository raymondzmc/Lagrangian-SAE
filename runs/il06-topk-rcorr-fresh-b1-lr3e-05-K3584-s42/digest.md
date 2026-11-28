# Digest: il06-topk-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: 14f57fb43f
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 128 neurons a layer (K = 3,584, 4.17% of a layer) in place of 64; the correction at 3e-05
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1...

## b. Hypothesis and predictions

**Hypothesis**

Reference for the final comparison at 128 a layer: the baseline's three-value grid, as at 64. No new method.

**Predictions**

- at 1e-4 near the old-text run of wave 1 (0.336)
- 1e-4 is the best of the three, as at 64

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.22% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.321 against train_kl_window_mean 0.337 over the last 10% of steps (-4.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.338 | 0.338 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.323 | 0.323 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.323 | 0.323 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2100: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.314 nats
- step 5000: kept set never stops changing (final rate 0.217 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.83 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.49 | 1.35 | 3580 | 1.00 | 0.0560 | 0.00126 |
| 20 | 1.22 | 1.19 | 3580 | 1.00 | 0.165 | 0.00352 |
| 40 | 0.818 | 0.875 | 3580 | 1.00 | 0.363 | 0.00732 |
| 60 | 0.695 | 0.730 | 3580 | 1.00 | 0.546 | 0.0101 |
| 120 | 0.572 | 0.597 | 3580 | 1.00 | 1.09 | 0.0149 |
| 220 | 0.507 | 0.524 | 3580 | 1.00 | 1.71 | 0.0184 |
| 420 | 0.465 | 0.468 | 3580 | 1.00 | 2.56 | 0.0222 |
| 800 | 0.423 | 0.447 | 3580 | 1.00 | 3.73 | 0.0267 |
| 1450 | 0.392 | 0.407 | 3580 | 1.00 | 5.05 | 0.0313 |
| 2700 | 0.349 | 0.374 | 3580 | 1.00 | 6.41 | 0.0362 |
| 5000 | 0.323 | 0.342 | 3580 | 1.00 | 6.97 | 0.0383 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.587 | 0.175 | 0.239 | 0.0643 | 0.859 | 0.773 |
| 1 | 128 | 0.492 | 0.171 | 0.337 | 0.0498 | 1.03 | 0.961 |
| 2 | 128 | 0.525 | 0.176 | 0.300 | 0.0537 | 1.13 | 1.05 |
| 3 | 128 | 0.583 | 0.148 | 0.269 | 0.0525 | 1.16 | 1.08 |
| 4 | 128 | 0.648 | 0.159 | 0.193 | 0.0479 | 1.21 | 1.11 |
| 5 | 128 | 0.664 | 0.159 | 0.177 | 0.0417 | 1.18 | 1.11 |
| 6 | 128 | 0.719 | 0.155 | 0.126 | 0.0391 | 1.24 | 1.15 |
| 7 | 128 | 0.704 | 0.145 | 0.151 | 0.0289 | 1.22 | 1.17 |
| 8 | 128 | 0.701 | 0.147 | 0.152 | 0.0231 | 1.27 | 1.18 |
| 9 | 128 | 0.678 | 0.135 | 0.186 | 0.0217 | 1.23 | 1.20 |
| 10 | 128 | 0.616 | 0.126 | 0.258 | 0.0221 | 1.20 | 1.23 |
| 11 | 128 | 0.693 | 0.125 | 0.182 | 0.0191 | 1.23 | 1.24 |
| 12 | 128 | 0.681 | 0.125 | 0.194 | 0.0181 | 1.23 | 1.24 |
| 13 | 128 | 0.690 | 0.125 | 0.185 | 0.0150 | 1.25 | 1.27 |
| 14 | 128 | 0.695 | 0.121 | 0.185 | 0.0153 | 1.27 | 1.31 |
| 15 | 128 | 0.651 | 0.116 | 0.233 | 0.0182 | 1.31 | 1.36 |
| 16 | 128 | 0.734 | 0.0850 | 0.181 | 0.0260 | 1.33 | 1.44 |
| 17 | 128 | 0.710 | 0.0743 | 0.216 | 0.0160 | 1.48 | 1.46 |
| 18 | 128 | 0.714 | 0.0692 | 0.217 | 0.0177 | 1.47 | 1.53 |
| 19 | 128 | 0.708 | 0.0510 | 0.241 | 0.0240 | 1.45 | 1.58 |
| 20 | 128 | 0.666 | 0.0411 | 0.293 | 0.0182 | 1.48 | 1.62 |
| 21 | 128 | 0.639 | 0.0294 | 0.331 | 0.0150 | 1.50 | 1.64 |
| 22 | 128 | 0.600 | 0.0253 | 0.375 | 0.0108 | 1.53 | 1.63 |
| 23 | 128 | 0.625 | 0.0238 | 0.352 | 0.0111 | 1.56 | 1.63 |
| 24 | 128 | 0.567 | 0.0183 | 0.415 | 0.0117 | 1.54 | 1.64 |
| 25 | 128 | 0.589 | 0.0181 | 0.393 | 0.0171 | 1.55 | 1.68 |
| 26 | 128 | 0.603 | 0.0150 | 0.382 | 0.0237 | 1.52 | 1.71 |
| 27 | 128 | 0.385 | 0.00498 | 0.610 | 0.0146 | 1.12 | 1.61 |

## h. Anomalies

- none flagged
