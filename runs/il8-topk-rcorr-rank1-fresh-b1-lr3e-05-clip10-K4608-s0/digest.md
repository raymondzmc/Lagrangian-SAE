# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s0

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s0
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s0
- git commit: 9ad152ae29
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.10% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.537 against train_kl_window_mean 0.597 over the last 10% of steps (-10.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.593 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.528 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.528 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1200: output_share_from_bypass at 90% of its final value
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 3200: spike: one training batch at 2.21 nats against a mean of 0.690 before it
- step 3650: spike: one training batch at 2.83 nats against a mean of 0.669 before it
- step 5000: best validation_kl on the probe batch: 0.528 nats
- step 5000: kept set never stops changing (final rate 0.297 per 100 steps)
- step 5000: spike: one training batch at 2.20 nats against a mean of 0.589 before it

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.50 | - | 4610 | 1.00 | 0 | 0 |
| 10 | 3.72 | 4.66 | 4610 | 1.00 | 0.197 | 0.00401 |
| 20 | 1.25 | 2.18 | 4610 | 1.00 | 0.539 | 0.00922 |
| 40 | 0.856 | 0.981 | 4610 | 1.00 | 1.33 | 0.0152 |
| 60 | 0.791 | 0.890 | 4610 | 1.00 | 2.22 | 0.0186 |
| 120 | 0.861 | 0.931 | 4610 | 1.00 | 5.25 | 0.0269 |
| 220 | 0.914 | 0.996 | 4610 | 1.00 | 8.55 | 0.0320 |
| 420 | 0.808 | 0.912 | 4610 | 1.00 | 12.5 | 0.0384 |
| 800 | 0.840 | 0.922 | 4610 | 1.00 | 17.3 | 0.0439 |
| 1450 | 0.714 | 0.823 | 4610 | 1.00 | 22.3 | 0.0489 |
| 2700 | 0.633 | 0.697 | 4610 | 1.00 | 26.7 | 0.0532 |
| 5000 | 0.528 | 0.623 | 4610 | 1.00 | 27.9 | 0.0527 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.322 | 0.415 | 0.263 | 0.110 | 4.17 | 4.07 |
| 1 | 128 | 0.342 | 0.423 | 0.235 | 0.0378 | 4.38 | 3.59 |
| 2 | 128 | 0.485 | 0.358 | 0.157 | 0.0304 | 4.28 | 3.59 |
| 3 | 128 | 0.534 | 0.316 | 0.150 | 0.0290 | 4.50 | 3.65 |
| 4 | 128 | 0.437 | 0.261 | 0.302 | 0.0353 | 4.61 | 3.80 |
| 5 | 128 | 0.502 | 0.223 | 0.276 | 0.0301 | 4.63 | 3.87 |
| 6 | 128 | 0.557 | 0.211 | 0.232 | 0.0396 | 4.47 | 3.92 |
| 7 | 128 | 0.617 | 0.236 | 0.147 | 0.0272 | 4.53 | 3.98 |
| 8 | 128 | 0.661 | 0.215 | 0.124 | 0.0307 | 4.55 | 4.02 |
| 9 | 128 | 0.645 | 0.216 | 0.139 | 0.0285 | 4.58 | 4.03 |
| 10 | 128 | 0.633 | 0.214 | 0.153 | 0.0328 | 4.59 | 4.02 |
| 11 | 128 | 0.623 | 0.219 | 0.158 | 0.0297 | 4.57 | 4.02 |
| 12 | 128 | 0.632 | 0.206 | 0.162 | 0.0313 | 4.59 | 4.03 |
| 13 | 128 | 0.643 | 0.220 | 0.138 | 0.0299 | 4.70 | 4.02 |
| 14 | 128 | 0.647 | 0.222 | 0.131 | 0.0273 | 4.72 | 4.02 |
| 15 | 128 | 0.667 | 0.226 | 0.107 | 0.0257 | 4.76 | 4.03 |
| 16 | 128 | 0.616 | 0.205 | 0.179 | 0.0246 | 4.74 | 4.06 |
| 17 | 128 | 0.647 | 0.224 | 0.129 | 0.0212 | 4.71 | 4.09 |
| 18 | 128 | 0.680 | 0.221 | 0.0983 | 0.0216 | 4.57 | 4.11 |
| 19 | 128 | 0.654 | 0.180 | 0.165 | 0.0198 | 4.58 | 4.14 |
| 20 | 128 | 0.706 | 0.182 | 0.112 | 0.0168 | 4.74 | 4.17 |
| 21 | 128 | 0.754 | 0.170 | 0.0757 | 0.0185 | 4.71 | 4.21 |
| 22 | 128 | 0.749 | 0.131 | 0.119 | 0.0221 | 4.71 | 4.30 |
| 23 | 128 | 0.732 | 0.102 | 0.166 | 0.0224 | 4.75 | 4.37 |
| 24 | 128 | 0.706 | 0.0803 | 0.214 | 0.0178 | 4.75 | 4.41 |
| 25 | 128 | 0.755 | 0.0756 | 0.170 | 0.0165 | 4.80 | 4.44 |
| 26 | 128 | 0.740 | 0.0656 | 0.194 | 0.0142 | 4.84 | 4.46 |
| 27 | 128 | 0.753 | 0.0581 | 0.188 | 0.0140 | 4.87 | 4.49 |
| 28 | 128 | 0.738 | 0.0462 | 0.215 | 0.0181 | 4.88 | 4.52 |
| 29 | 128 | 0.702 | 0.0378 | 0.260 | 0.0138 | 4.89 | 4.54 |
| 30 | 128 | 0.663 | 0.0311 | 0.306 | 0.0149 | 4.93 | 4.57 |
| 31 | 128 | 0.667 | 0.0275 | 0.305 | 0.0245 | 4.93 | 4.60 |
| 32 | 128 | 0.706 | 0.0272 | 0.267 | 0.0284 | 4.97 | 4.67 |
| 33 | 128 | 0.641 | 0.0224 | 0.336 | 0.0212 | 4.85 | 4.70 |
| 34 | 128 | 0.388 | 0.0139 | 0.598 | 0.0487 | 4.61 | 4.64 |
| 35 | 128 | 0.636 | 0.00575 | 0.359 | 0.0462 | 3.43 | 4.44 |

## h. Anomalies

- the probe took 1050 of 3700 seconds, over the 10% allowed
