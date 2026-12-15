# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s1

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K1152-s1
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 1152 against K 1152, +0.0%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.831 against train_kl_window_mean 0.883 over the last 10% of steps (-5.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.878 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.815 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.815 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1152 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 210: spike: one training batch at 6.06 nats against a mean of 1.46 before it
- step 1450: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2150: spike: one training batch at 3.87 nats against a mean of 1.09 before it
- step 3000: spike: one training batch at 3.12 nats against a mean of 1.08 before it
- step 4950: best validation_kl on the probe batch: 0.810 nats
- step 5000: kept set never stops changing (final rate 0.352 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.24 | - | 1150 | 1.00 | 0 | 0 |
| 10 | 5.77 | 6.05 | 1150 | 1.00 | 0.158 | 0.00392 |
| 20 | 5.09 | 5.34 | 1150 | 1.00 | 0.444 | 0.0107 |
| 40 | 1.99 | 2.45 | 1150 | 1.00 | 1.27 | 0.0196 |
| 60 | 1.46 | 1.68 | 1150 | 1.00 | 2.36 | 0.0283 |
| 120 | 1.48 | 1.45 | 1150 | 1.00 | 5.79 | 0.0361 |
| 220 | 1.42 | 1.73 | 1150 | 1.00 | 9.23 | 0.0466 |
| 420 | 1.21 | 1.28 | 1150 | 1.00 | 13.1 | 0.0505 |
| 800 | 1.17 | 1.23 | 1150 | 1.00 | 17.9 | 0.0574 |
| 1450 | 1.17 | 1.24 | 1150 | 1.00 | 23.1 | 0.0643 |
| 2700 | 0.955 | 1.01 | 1150 | 1.00 | 27.7 | 0.0690 |
| 5000 | 0.815 | 0.890 | 1150 | 1.00 | 29.0 | 0.0700 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.304 | 0.418 | 0.278 | 0.142 | 4.20 | 4.09 |
| 1 | 32.0 | 0.325 | 0.460 | 0.215 | 0.0347 | 4.30 | 3.54 |
| 2 | 32.0 | 0.428 | 0.424 | 0.148 | 0.0283 | 4.38 | 3.50 |
| 3 | 32.0 | 0.505 | 0.356 | 0.138 | 0.0352 | 4.58 | 3.60 |
| 4 | 32.0 | 0.430 | 0.292 | 0.278 | 0.0415 | 4.66 | 3.75 |
| 5 | 32.0 | 0.487 | 0.259 | 0.254 | 0.0373 | 4.74 | 3.86 |
| 6 | 32.0 | 0.532 | 0.239 | 0.229 | 0.0650 | 4.57 | 3.89 |
| 7 | 32.0 | 0.601 | 0.265 | 0.134 | 0.0362 | 4.69 | 3.98 |
| 8 | 32.0 | 0.646 | 0.240 | 0.115 | 0.0428 | 4.70 | 4.02 |
| 9 | 32.0 | 0.626 | 0.238 | 0.136 | 0.0344 | 4.70 | 4.04 |
| 10 | 32.0 | 0.619 | 0.233 | 0.148 | 0.0380 | 4.77 | 4.05 |
| 11 | 32.0 | 0.600 | 0.242 | 0.159 | 0.0395 | 4.78 | 4.05 |
| 12 | 32.0 | 0.608 | 0.226 | 0.166 | 0.0429 | 4.78 | 4.06 |
| 13 | 32.0 | 0.610 | 0.243 | 0.146 | 0.0342 | 4.86 | 4.07 |
| 14 | 32.0 | 0.616 | 0.246 | 0.138 | 0.0354 | 4.86 | 4.08 |
| 15 | 32.0 | 0.627 | 0.256 | 0.117 | 0.0305 | 4.92 | 4.08 |
| 16 | 32.0 | 0.596 | 0.227 | 0.177 | 0.0283 | 4.89 | 4.10 |
| 17 | 32.0 | 0.610 | 0.252 | 0.138 | 0.0286 | 4.93 | 4.13 |
| 18 | 32.0 | 0.643 | 0.247 | 0.110 | 0.0274 | 4.79 | 4.14 |
| 19 | 32.0 | 0.610 | 0.209 | 0.181 | 0.0257 | 4.83 | 4.16 |
| 20 | 32.0 | 0.669 | 0.208 | 0.122 | 0.0236 | 4.95 | 4.19 |
| 21 | 32.0 | 0.717 | 0.196 | 0.0872 | 0.0274 | 4.93 | 4.24 |
| 22 | 32.0 | 0.721 | 0.149 | 0.130 | 0.0322 | 4.94 | 4.34 |
| 23 | 32.0 | 0.702 | 0.117 | 0.181 | 0.0337 | 5.04 | 4.44 |
| 24 | 32.0 | 0.666 | 0.0943 | 0.240 | 0.0274 | 5.03 | 4.54 |
| 25 | 32.0 | 0.715 | 0.0922 | 0.193 | 0.0239 | 5.12 | 4.62 |
| 26 | 32.0 | 0.694 | 0.0832 | 0.222 | 0.0242 | 5.18 | 4.69 |
| 27 | 32.0 | 0.700 | 0.0784 | 0.221 | 0.0261 | 5.21 | 4.77 |
| 28 | 32.0 | 0.680 | 0.0672 | 0.253 | 0.0283 | 5.20 | 4.86 |
| 29 | 32.0 | 0.639 | 0.0572 | 0.304 | 0.0269 | 5.24 | 4.91 |
| 30 | 32.0 | 0.589 | 0.0491 | 0.362 | 0.0288 | 5.29 | 4.96 |
| 31 | 32.0 | 0.587 | 0.0454 | 0.367 | 0.0413 | 5.27 | 5.02 |
| 32 | 32.0 | 0.627 | 0.0443 | 0.328 | 0.0351 | 5.33 | 5.14 |
| 33 | 32.0 | 0.549 | 0.0356 | 0.415 | 0.0362 | 5.03 | 5.19 |
| 34 | 32.0 | 0.306 | 0.0196 | 0.674 | 0.0835 | 4.70 | 5.18 |
| 35 | 32.0 | 0.530 | 0.00849 | 0.461 | 0.132 | 3.28 | 4.94 |

## h. Anomalies

- the probe took 1060 of 3710 seconds, over the 10% allowed
