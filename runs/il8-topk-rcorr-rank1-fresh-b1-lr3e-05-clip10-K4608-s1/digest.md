# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s1

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s1
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 4608 against K 4608, +0.0%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.58% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.550 against train_kl_window_mean 0.596 over the last 10% of steps (-7.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.589 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.538 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.538 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 120: spike: one training batch at 5.07 nats against a mean of 0.940 before it
- step 1150: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 2.84 nats against a mean of 0.680 before it
- step 3650: spike: one training batch at 3.06 nats against a mean of 0.658 before it
- step 5000: best validation_kl on the probe batch: 0.538 nats
- step 5000: kept set never stops changing (final rate 0.294 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.49 | - | 4610 | 1.00 | 0 | 0 |
| 10 | 3.68 | 4.89 | 4610 | 1.00 | 0.178 | 0.00373 |
| 20 | 1.31 | 2.29 | 4610 | 1.00 | 0.515 | 0.00902 |
| 40 | 0.867 | 1.02 | 4610 | 1.00 | 1.31 | 0.0152 |
| 60 | 0.834 | 0.912 | 4610 | 1.00 | 2.23 | 0.0189 |
| 120 | 0.898 | 1.38 | 4610 | 1.00 | 5.21 | 0.0281 |
| 220 | 0.859 | 0.960 | 4610 | 1.00 | 8.53 | 0.0336 |
| 420 | 0.797 | 0.852 | 4610 | 1.00 | 12.5 | 0.0369 |
| 800 | 0.827 | 0.891 | 4610 | 1.00 | 17.3 | 0.0437 |
| 1450 | 0.803 | 0.820 | 4610 | 1.00 | 22.3 | 0.0490 |
| 2700 | 0.644 | 0.707 | 4610 | 1.00 | 26.8 | 0.0531 |
| 5000 | 0.538 | 0.599 | 4610 | 1.00 | 27.9 | 0.0530 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.318 | 0.418 | 0.264 | 0.123 | 4.20 | 4.15 |
| 1 | 128 | 0.347 | 0.420 | 0.233 | 0.0319 | 4.35 | 3.66 |
| 2 | 128 | 0.476 | 0.364 | 0.160 | 0.0287 | 4.23 | 3.61 |
| 3 | 128 | 0.530 | 0.318 | 0.152 | 0.0329 | 4.47 | 3.65 |
| 4 | 128 | 0.439 | 0.259 | 0.302 | 0.0367 | 4.61 | 3.79 |
| 5 | 128 | 0.501 | 0.224 | 0.275 | 0.0331 | 4.63 | 3.88 |
| 6 | 128 | 0.544 | 0.206 | 0.250 | 0.0416 | 4.49 | 3.92 |
| 7 | 128 | 0.614 | 0.237 | 0.148 | 0.0251 | 4.54 | 3.98 |
| 8 | 128 | 0.663 | 0.215 | 0.122 | 0.0318 | 4.55 | 4.02 |
| 9 | 128 | 0.640 | 0.218 | 0.142 | 0.0283 | 4.57 | 4.03 |
| 10 | 128 | 0.634 | 0.215 | 0.151 | 0.0335 | 4.57 | 4.03 |
| 11 | 128 | 0.624 | 0.219 | 0.157 | 0.0288 | 4.56 | 4.02 |
| 12 | 128 | 0.632 | 0.208 | 0.160 | 0.0293 | 4.58 | 4.03 |
| 13 | 128 | 0.641 | 0.221 | 0.138 | 0.0296 | 4.69 | 4.02 |
| 14 | 128 | 0.641 | 0.228 | 0.131 | 0.0276 | 4.73 | 4.03 |
| 15 | 128 | 0.662 | 0.229 | 0.109 | 0.0250 | 4.76 | 4.04 |
| 16 | 128 | 0.618 | 0.213 | 0.169 | 0.0249 | 4.76 | 4.07 |
| 17 | 128 | 0.646 | 0.229 | 0.125 | 0.0217 | 4.76 | 4.10 |
| 18 | 128 | 0.680 | 0.223 | 0.0968 | 0.0228 | 4.60 | 4.13 |
| 19 | 128 | 0.659 | 0.181 | 0.160 | 0.0197 | 4.61 | 4.15 |
| 20 | 128 | 0.705 | 0.185 | 0.111 | 0.0164 | 4.77 | 4.18 |
| 21 | 128 | 0.752 | 0.171 | 0.0773 | 0.0188 | 4.73 | 4.22 |
| 22 | 128 | 0.753 | 0.131 | 0.116 | 0.0220 | 4.72 | 4.31 |
| 23 | 128 | 0.733 | 0.103 | 0.164 | 0.0226 | 4.77 | 4.38 |
| 24 | 128 | 0.704 | 0.0807 | 0.216 | 0.0175 | 4.76 | 4.43 |
| 25 | 128 | 0.753 | 0.0762 | 0.170 | 0.0163 | 4.83 | 4.46 |
| 26 | 128 | 0.739 | 0.0662 | 0.195 | 0.0143 | 4.87 | 4.49 |
| 27 | 128 | 0.752 | 0.0589 | 0.189 | 0.0136 | 4.89 | 4.51 |
| 28 | 128 | 0.741 | 0.0466 | 0.212 | 0.0172 | 4.89 | 4.55 |
| 29 | 128 | 0.704 | 0.0379 | 0.259 | 0.0138 | 4.90 | 4.56 |
| 30 | 128 | 0.665 | 0.0315 | 0.304 | 0.0155 | 4.95 | 4.59 |
| 31 | 128 | 0.672 | 0.0278 | 0.300 | 0.0241 | 4.94 | 4.63 |
| 32 | 128 | 0.707 | 0.0274 | 0.266 | 0.0283 | 5.00 | 4.69 |
| 33 | 128 | 0.641 | 0.0222 | 0.337 | 0.0211 | 4.86 | 4.72 |
| 34 | 128 | 0.390 | 0.0138 | 0.596 | 0.0474 | 4.62 | 4.67 |
| 35 | 128 | 0.628 | 0.00578 | 0.366 | 0.0480 | 3.46 | 4.46 |

## h. Anomalies

- the probe took 1050 of 3710 seconds, over the 10% allowed
