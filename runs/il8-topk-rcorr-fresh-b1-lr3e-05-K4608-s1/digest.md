# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K4608-s1

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K4608-s1
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4608 against K 4608, +0.0%)
- NaN or spike: yes (0 non-finite values, 29 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.74% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.565 against train_kl_window_mean 0.621 over the last 10% of steps (-9.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.615 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.544 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.544 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 310: spike: one training batch at 4.12 nats against a mean of 0.824 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 1750: spike: one training batch at 3.61 nats against a mean of 0.762 before it
- step 1950: spike: one training batch at 3.88 nats against a mean of 0.775 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.544 nats
- step 5000: kept set never stops changing (final rate 0.327 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.50 | - | 4610 | 1.00 | 0 | 0 |
| 10 | 3.87 | 4.92 | 4610 | 1.00 | 0.173 | 0.00353 |
| 20 | 1.49 | 2.65 | 4610 | 1.00 | 0.479 | 0.00822 |
| 40 | 0.947 | 1.11 | 4610 | 1.00 | 1.02 | 0.0123 |
| 60 | 0.792 | 0.956 | 4610 | 1.00 | 1.51 | 0.0147 |
| 120 | 0.759 | 0.910 | 4610 | 1.00 | 3.52 | 0.0201 |
| 220 | 0.688 | 0.795 | 4610 | 1.00 | 5.88 | 0.0246 |
| 420 | 0.831 | 0.781 | 4610 | 1.00 | 10.4 | 0.0334 |
| 800 | 0.818 | 0.841 | 4610 | 1.00 | 14.2 | 0.0391 |
| 1450 | 0.739 | 0.763 | 4610 | 1.00 | 19.0 | 0.0427 |
| 2700 | 0.668 | 0.750 | 4610 | 1.00 | 24.6 | 0.0508 |
| 5000 | 0.544 | 0.618 | 4610 | 1.00 | 25.7 | 0.0502 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.306 | 0.440 | 0.253 | 0.278 | 4.00 | 4.00 |
| 1 | 128 | 0.319 | 0.514 | 0.167 | 0.0547 | 4.26 | 3.59 |
| 2 | 128 | 0.398 | 0.461 | 0.141 | 0.0404 | 4.18 | 3.44 |
| 3 | 128 | 0.496 | 0.356 | 0.147 | 0.0320 | 4.25 | 3.38 |
| 4 | 128 | 0.427 | 0.256 | 0.317 | 0.0300 | 4.28 | 3.48 |
| 5 | 128 | 0.494 | 0.217 | 0.290 | 0.0306 | 4.31 | 3.49 |
| 6 | 128 | 0.583 | 0.177 | 0.240 | 0.0359 | 4.06 | 3.54 |
| 7 | 128 | 0.624 | 0.215 | 0.161 | 0.0266 | 4.09 | 3.57 |
| 8 | 128 | 0.666 | 0.200 | 0.133 | 0.0321 | 4.00 | 3.57 |
| 9 | 128 | 0.650 | 0.199 | 0.151 | 0.0314 | 3.83 | 3.54 |
| 10 | 128 | 0.641 | 0.198 | 0.161 | 0.0319 | 3.98 | 3.49 |
| 11 | 128 | 0.632 | 0.201 | 0.167 | 0.0298 | 3.80 | 3.48 |
| 12 | 128 | 0.642 | 0.188 | 0.170 | 0.0296 | 4.02 | 3.48 |
| 13 | 128 | 0.654 | 0.201 | 0.145 | 0.0304 | 3.99 | 3.47 |
| 14 | 128 | 0.654 | 0.206 | 0.140 | 0.0285 | 4.08 | 3.47 |
| 15 | 128 | 0.677 | 0.208 | 0.115 | 0.0250 | 4.07 | 3.49 |
| 16 | 128 | 0.632 | 0.188 | 0.181 | 0.0231 | 4.04 | 3.53 |
| 17 | 128 | 0.657 | 0.208 | 0.135 | 0.0203 | 4.03 | 3.60 |
| 18 | 128 | 0.694 | 0.202 | 0.104 | 0.0217 | 4.04 | 3.63 |
| 19 | 128 | 0.662 | 0.166 | 0.172 | 0.0186 | 4.12 | 3.67 |
| 20 | 128 | 0.715 | 0.167 | 0.118 | 0.0160 | 4.37 | 3.70 |
| 21 | 128 | 0.761 | 0.157 | 0.0820 | 0.0195 | 4.36 | 3.74 |
| 22 | 128 | 0.754 | 0.121 | 0.125 | 0.0214 | 4.52 | 3.90 |
| 23 | 128 | 0.733 | 0.0929 | 0.174 | 0.0232 | 4.57 | 3.97 |
| 24 | 128 | 0.700 | 0.0725 | 0.228 | 0.0168 | 4.52 | 4.03 |
| 25 | 128 | 0.752 | 0.0685 | 0.179 | 0.0155 | 4.67 | 4.12 |
| 26 | 128 | 0.735 | 0.0594 | 0.205 | 0.0138 | 4.73 | 4.16 |
| 27 | 128 | 0.748 | 0.0536 | 0.198 | 0.0132 | 4.68 | 4.21 |
| 28 | 128 | 0.735 | 0.0429 | 0.222 | 0.0157 | 4.72 | 4.25 |
| 29 | 128 | 0.695 | 0.0355 | 0.269 | 0.0131 | 4.46 | 4.30 |
| 30 | 128 | 0.655 | 0.0295 | 0.315 | 0.0142 | 4.76 | 4.30 |
| 31 | 128 | 0.662 | 0.0261 | 0.312 | 0.0222 | 4.71 | 4.34 |
| 32 | 128 | 0.698 | 0.0261 | 0.276 | 0.0249 | 4.81 | 4.41 |
| 33 | 128 | 0.633 | 0.0212 | 0.346 | 0.0205 | 4.58 | 4.45 |
| 34 | 128 | 0.379 | 0.0132 | 0.608 | 0.0493 | 4.40 | 4.43 |
| 35 | 128 | 0.636 | 0.00520 | 0.359 | 0.0434 | 3.21 | 4.26 |

## h. Anomalies

- layer 0 alone costs 0.278 nats, 11.1 times the median layer
- the probe took 2520 of 24600 seconds, over the 10% allowed
- layers whose output is more than half bypass: [1]
