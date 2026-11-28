# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 0af6d83547
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 32 neurons a layer (K = 896, 0.52% of a layer) in place of 64; the rate is 64's, not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, ...

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the correction at 32 a layer on Qwen3-1.7B, seed 42. No new method.

**Predictions**

- above the run at 64 a layer (0.5480); under-trained

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.83% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.645 against train_kl_window_mean 0.718 over the last 10% of steps (-10.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.712 | 0.712 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.643 | 0.643 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.643 | 0.643 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1700: spike: one training batch at 2.94 nats against a mean of 0.888 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 2.86 nats against a mean of 0.873 before it
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3750: spike: one training batch at 2.15 nats against a mean of 0.781 before it
- step 4750: best validation_kl on the probe batch: 0.638 nats
- step 5000: kept set never stops changing (final rate 0.314 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000123)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.40 | - | 896 | 1.00 | 0 | 0 |
| 10 | 5.48 | 5.98 | 896 | 1.00 | 0.255 | 0.00187 |
| 20 | 4.47 | 4.67 | 896 | 1.00 | 0.573 | 0.00314 |
| 40 | 2.70 | 2.92 | 896 | 1.00 | 1.15 | 0.00660 |
| 60 | 1.67 | 2.02 | 896 | 1.00 | 1.77 | 0.00917 |
| 120 | 1.19 | 1.25 | 896 | 1.00 | 3.63 | 0.0115 |
| 220 | 1.08 | 1.14 | 896 | 1.00 | 6.04 | 0.0133 |
| 420 | 0.975 | 1.03 | 896 | 1.00 | 9.59 | 0.0155 |
| 800 | 0.886 | 0.947 | 896 | 1.00 | 14.2 | 0.0185 |
| 1450 | 0.823 | 0.889 | 896 | 1.00 | 20.3 | 0.0221 |
| 2700 | 0.828 | 0.834 | 896 | 1.00 | 27.0 | 0.0269 |
| 5000 | 0.643 | 0.711 | 896 | 1.00 | 28.9 | 0.0280 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.532 | 0.238 | 0.229 | 0.0840 | 2.43 | 2.22 |
| 1 | 32.0 | 0.450 | 0.222 | 0.329 | 0.0701 | 3.52 | 2.79 |
| 2 | 32.0 | 0.562 | 0.241 | 0.198 | 0.0888 | 3.98 | 3.12 |
| 3 | 32.0 | 0.511 | 0.203 | 0.286 | 0.0751 | 4.50 | 3.40 |
| 4 | 32.0 | 0.632 | 0.207 | 0.161 | 0.0724 | 4.91 | 3.33 |
| 5 | 32.0 | 0.675 | 0.191 | 0.134 | 0.0692 | 4.47 | 3.29 |
| 6 | 32.0 | 0.698 | 0.184 | 0.118 | 0.0599 | 4.97 | 3.43 |
| 7 | 32.0 | 0.689 | 0.182 | 0.129 | 0.0535 | 5.12 | 3.60 |
| 8 | 32.0 | 0.705 | 0.170 | 0.125 | 0.0460 | 5.08 | 3.69 |
| 9 | 32.0 | 0.675 | 0.150 | 0.175 | 0.0496 | 5.12 | 3.92 |
| 10 | 32.0 | 0.593 | 0.123 | 0.284 | 0.0488 | 5.06 | 4.04 |
| 11 | 32.0 | 0.677 | 0.141 | 0.182 | 0.0390 | 4.86 | 4.20 |
| 12 | 32.0 | 0.698 | 0.142 | 0.159 | 0.0345 | 5.00 | 4.26 |
| 13 | 32.0 | 0.698 | 0.139 | 0.163 | 0.0289 | 5.13 | 4.37 |
| 14 | 32.0 | 0.719 | 0.127 | 0.154 | 0.0296 | 5.22 | 4.45 |
| 15 | 32.0 | 0.681 | 0.115 | 0.204 | 0.0315 | 5.09 | 4.80 |
| 16 | 32.0 | 0.738 | 0.0775 | 0.184 | 0.0573 | 5.81 | 5.05 |
| 17 | 32.0 | 0.716 | 0.0589 | 0.225 | 0.0338 | 6.06 | 5.07 |
| 18 | 32.0 | 0.715 | 0.0523 | 0.232 | 0.0342 | 6.02 | 5.39 |
| 19 | 32.0 | 0.725 | 0.0387 | 0.236 | 0.0431 | 6.20 | 5.62 |
| 20 | 32.0 | 0.661 | 0.0321 | 0.307 | 0.0366 | 6.80 | 6.57 |
| 21 | 32.0 | 0.662 | 0.0264 | 0.312 | 0.0374 | 6.92 | 6.84 |
| 22 | 32.0 | 0.619 | 0.0225 | 0.358 | 0.0325 | 7.05 | 7.20 |
| 23 | 32.0 | 0.616 | 0.0222 | 0.362 | 0.0290 | 7.23 | 7.19 |
| 24 | 32.0 | 0.523 | 0.0163 | 0.461 | 0.0363 | 6.67 | 7.32 |
| 25 | 32.0 | 0.509 | 0.0145 | 0.476 | 0.0489 | 6.77 | 7.56 |
| 26 | 32.0 | 0.373 | 0.0111 | 0.616 | 0.0710 | 6.01 | 7.60 |
| 27 | 32.0 | 0.419 | 0.00370 | 0.577 | 0.128 | 3.80 | 7.10 |

## h. Anomalies

- none flagged
