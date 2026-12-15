# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s42

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K2304-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.30% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.661 against train_kl_window_mean 0.740 over the last 10% of steps (-10.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.731 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.655 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.655 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 800: spike: one training batch at 2.66 nats against a mean of 1.04 before it
- step 1050: spike: one training batch at 2.98 nats against a mean of 1.04 before it
- step 1300: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 2.48 nats against a mean of 0.945 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4700: best validation_kl on the probe batch: 0.652 nats
- step 5000: kept set never stops changing (final rate 0.321 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.91 | - | 2300 | 1.00 | 0 | 0 |
| 10 | 5.41 | 5.42 | 2300 | 1.00 | 0.173 | 0.00382 |
| 20 | 3.06 | 4.31 | 2300 | 1.00 | 0.485 | 0.00889 |
| 40 | 1.24 | 1.50 | 2300 | 1.00 | 1.32 | 0.0175 |
| 60 | 1.10 | 1.28 | 2300 | 1.00 | 2.29 | 0.0211 |
| 120 | 1.11 | 1.26 | 2300 | 1.00 | 5.41 | 0.0320 |
| 220 | 1.01 | 1.27 | 2300 | 1.00 | 8.73 | 0.0369 |
| 420 | 0.969 | 1.10 | 2300 | 1.00 | 12.6 | 0.0418 |
| 800 | 0.969 | 1.04 | 2300 | 1.00 | 17.4 | 0.0480 |
| 1450 | 0.860 | 0.979 | 2300 | 1.00 | 22.4 | 0.0537 |
| 2700 | 0.759 | 0.908 | 2300 | 1.00 | 27.1 | 0.0594 |
| 5000 | 0.655 | 0.731 | 2300 | 1.00 | 28.3 | 0.0596 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.308 | 0.429 | 0.263 | 0.139 | 4.31 | 4.23 |
| 1 | 64.0 | 0.326 | 0.457 | 0.217 | 0.0411 | 4.57 | 3.68 |
| 2 | 64.0 | 0.444 | 0.402 | 0.153 | 0.0310 | 4.37 | 3.62 |
| 3 | 64.0 | 0.523 | 0.334 | 0.143 | 0.0354 | 4.56 | 3.67 |
| 4 | 64.0 | 0.433 | 0.279 | 0.289 | 0.0394 | 4.65 | 3.78 |
| 5 | 64.0 | 0.499 | 0.238 | 0.263 | 0.0312 | 4.66 | 3.85 |
| 6 | 64.0 | 0.558 | 0.218 | 0.224 | 0.0578 | 4.47 | 3.89 |
| 7 | 64.0 | 0.615 | 0.247 | 0.137 | 0.0278 | 4.57 | 3.97 |
| 8 | 64.0 | 0.655 | 0.226 | 0.119 | 0.0381 | 4.59 | 4.00 |
| 9 | 64.0 | 0.636 | 0.225 | 0.139 | 0.0327 | 4.61 | 4.01 |
| 10 | 64.0 | 0.623 | 0.224 | 0.152 | 0.0351 | 4.63 | 4.01 |
| 11 | 64.0 | 0.611 | 0.228 | 0.161 | 0.0333 | 4.63 | 4.01 |
| 12 | 64.0 | 0.620 | 0.213 | 0.167 | 0.0382 | 4.65 | 4.01 |
| 13 | 64.0 | 0.628 | 0.228 | 0.144 | 0.0316 | 4.73 | 4.01 |
| 14 | 64.0 | 0.632 | 0.231 | 0.137 | 0.0322 | 4.75 | 4.02 |
| 15 | 64.0 | 0.649 | 0.238 | 0.114 | 0.0277 | 4.80 | 4.03 |
| 16 | 64.0 | 0.603 | 0.217 | 0.181 | 0.0278 | 4.76 | 4.05 |
| 17 | 64.0 | 0.624 | 0.239 | 0.137 | 0.0247 | 4.75 | 4.08 |
| 18 | 64.0 | 0.662 | 0.234 | 0.105 | 0.0242 | 4.62 | 4.09 |
| 19 | 64.0 | 0.633 | 0.194 | 0.173 | 0.0216 | 4.63 | 4.12 |
| 20 | 64.0 | 0.689 | 0.195 | 0.117 | 0.0205 | 4.81 | 4.15 |
| 21 | 64.0 | 0.737 | 0.181 | 0.0811 | 0.0226 | 4.76 | 4.19 |
| 22 | 64.0 | 0.737 | 0.140 | 0.123 | 0.0282 | 4.78 | 4.30 |
| 23 | 64.0 | 0.718 | 0.109 | 0.173 | 0.0291 | 4.85 | 4.38 |
| 24 | 64.0 | 0.690 | 0.0864 | 0.223 | 0.0223 | 4.84 | 4.45 |
| 25 | 64.0 | 0.741 | 0.0816 | 0.178 | 0.0204 | 4.92 | 4.50 |
| 26 | 64.0 | 0.722 | 0.0725 | 0.205 | 0.0189 | 4.97 | 4.55 |
| 27 | 64.0 | 0.734 | 0.0661 | 0.200 | 0.0198 | 5.00 | 4.60 |
| 28 | 64.0 | 0.715 | 0.0544 | 0.231 | 0.0216 | 5.01 | 4.66 |
| 29 | 64.0 | 0.677 | 0.0456 | 0.278 | 0.0196 | 5.02 | 4.70 |
| 30 | 64.0 | 0.632 | 0.0384 | 0.330 | 0.0222 | 5.06 | 4.73 |
| 31 | 64.0 | 0.636 | 0.0347 | 0.330 | 0.0319 | 5.08 | 4.78 |
| 32 | 64.0 | 0.671 | 0.0346 | 0.295 | 0.0293 | 5.11 | 4.86 |
| 33 | 64.0 | 0.603 | 0.0277 | 0.370 | 0.0289 | 4.92 | 4.90 |
| 34 | 64.0 | 0.346 | 0.0162 | 0.638 | 0.0628 | 4.63 | 4.86 |
| 35 | 64.0 | 0.598 | 0.00659 | 0.396 | 0.0826 | 3.35 | 4.66 |

## h. Anomalies

- the probe took 1060 of 3740 seconds, over the 10% allowed
