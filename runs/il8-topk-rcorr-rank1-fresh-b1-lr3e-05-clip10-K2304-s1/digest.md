# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s1

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s1
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s1
- git commit: 9ad152ae29
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -6.45% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.655 against train_kl_window_mean 0.725 over the last 10% of steps (-9.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.719 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.638 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.638 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1250: output_share_from_bypass at 90% of its final value
- step 1250: spike: one training batch at 3.14 nats against a mean of 1.01 before it
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2800: spike: one training batch at 2.77 nats against a mean of 0.853 before it
- step 3300: spike: one training batch at 2.58 nats against a mean of 0.818 before it
- step 4950: best validation_kl on the probe batch: 0.632 nats
- step 5000: kept set never stops changing (final rate 0.354 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.90 | - | 2300 | 1.00 | 0 | 0 |
| 10 | 5.30 | 5.69 | 2300 | 1.00 | 0.166 | 0.00392 |
| 20 | 2.92 | 4.11 | 2300 | 1.00 | 0.473 | 0.00895 |
| 40 | 1.25 | 1.50 | 2300 | 1.00 | 1.31 | 0.0181 |
| 60 | 1.10 | 1.22 | 2300 | 1.00 | 2.30 | 0.0221 |
| 120 | 0.990 | 1.36 | 2300 | 1.00 | 5.46 | 0.0308 |
| 220 | 1.25 | 1.19 | 2300 | 1.00 | 8.73 | 0.0368 |
| 420 | 0.986 | 1.02 | 2300 | 1.00 | 12.6 | 0.0418 |
| 800 | 0.934 | 1.07 | 2300 | 1.00 | 17.5 | 0.0501 |
| 1450 | 0.887 | 0.991 | 2300 | 1.00 | 22.5 | 0.0550 |
| 2700 | 0.766 | 0.836 | 2300 | 1.00 | 27.0 | 0.0590 |
| 5000 | 0.638 | 0.729 | 2300 | 1.00 | 28.2 | 0.0595 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.311 | 0.419 | 0.270 | 0.131 | 4.20 | 4.07 |
| 1 | 64.0 | 0.329 | 0.447 | 0.224 | 0.0350 | 4.36 | 3.58 |
| 2 | 64.0 | 0.472 | 0.374 | 0.153 | 0.0319 | 4.34 | 3.54 |
| 3 | 64.0 | 0.518 | 0.334 | 0.148 | 0.0353 | 4.51 | 3.60 |
| 4 | 64.0 | 0.422 | 0.279 | 0.299 | 0.0435 | 4.58 | 3.73 |
| 5 | 64.0 | 0.492 | 0.241 | 0.267 | 0.0363 | 4.63 | 3.82 |
| 6 | 64.0 | 0.537 | 0.220 | 0.243 | 0.0555 | 4.46 | 3.85 |
| 7 | 64.0 | 0.608 | 0.250 | 0.143 | 0.0287 | 4.54 | 3.93 |
| 8 | 64.0 | 0.655 | 0.225 | 0.120 | 0.0366 | 4.57 | 3.97 |
| 9 | 64.0 | 0.635 | 0.225 | 0.140 | 0.0311 | 4.58 | 3.99 |
| 10 | 64.0 | 0.628 | 0.220 | 0.151 | 0.0342 | 4.61 | 3.99 |
| 11 | 64.0 | 0.615 | 0.227 | 0.158 | 0.0359 | 4.62 | 3.99 |
| 12 | 64.0 | 0.625 | 0.213 | 0.163 | 0.0389 | 4.63 | 4.00 |
| 13 | 64.0 | 0.628 | 0.230 | 0.143 | 0.0320 | 4.71 | 4.00 |
| 14 | 64.0 | 0.635 | 0.232 | 0.133 | 0.0319 | 4.74 | 4.01 |
| 15 | 64.0 | 0.650 | 0.238 | 0.112 | 0.0271 | 4.77 | 4.02 |
| 16 | 64.0 | 0.612 | 0.216 | 0.172 | 0.0260 | 4.75 | 4.04 |
| 17 | 64.0 | 0.629 | 0.239 | 0.131 | 0.0243 | 4.76 | 4.07 |
| 18 | 64.0 | 0.662 | 0.235 | 0.103 | 0.0264 | 4.62 | 4.09 |
| 19 | 64.0 | 0.637 | 0.195 | 0.169 | 0.0226 | 4.64 | 4.12 |
| 20 | 64.0 | 0.689 | 0.196 | 0.115 | 0.0195 | 4.79 | 4.14 |
| 21 | 64.0 | 0.737 | 0.182 | 0.0813 | 0.0228 | 4.77 | 4.19 |
| 22 | 64.0 | 0.737 | 0.140 | 0.123 | 0.0281 | 4.78 | 4.29 |
| 23 | 64.0 | 0.719 | 0.109 | 0.172 | 0.0302 | 4.85 | 4.37 |
| 24 | 64.0 | 0.687 | 0.0861 | 0.227 | 0.0223 | 4.85 | 4.45 |
| 25 | 64.0 | 0.739 | 0.0820 | 0.179 | 0.0199 | 4.92 | 4.50 |
| 26 | 64.0 | 0.720 | 0.0726 | 0.207 | 0.0184 | 4.98 | 4.55 |
| 27 | 64.0 | 0.731 | 0.0664 | 0.203 | 0.0191 | 5.00 | 4.60 |
| 28 | 64.0 | 0.716 | 0.0545 | 0.230 | 0.0208 | 5.02 | 4.66 |
| 29 | 64.0 | 0.676 | 0.0456 | 0.278 | 0.0194 | 5.03 | 4.70 |
| 30 | 64.0 | 0.632 | 0.0386 | 0.329 | 0.0230 | 5.08 | 4.74 |
| 31 | 64.0 | 0.638 | 0.0351 | 0.327 | 0.0322 | 5.08 | 4.78 |
| 32 | 64.0 | 0.674 | 0.0345 | 0.292 | 0.0291 | 5.13 | 4.87 |
| 33 | 64.0 | 0.602 | 0.0278 | 0.370 | 0.0287 | 4.95 | 4.91 |
| 34 | 64.0 | 0.349 | 0.0162 | 0.635 | 0.0626 | 4.66 | 4.88 |
| 35 | 64.0 | 0.595 | 0.00663 | 0.399 | 0.0845 | 3.39 | 4.68 |

## h. Anomalies

- the probe took 1050 of 3700 seconds, over the 10% allowed
