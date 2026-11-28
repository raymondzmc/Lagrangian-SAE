# Digest: il06-topk-rcorr-lr0.0001-K7168-s42

## a. Header

- run: il06-topk-rcorr-lr0.0001-K7168-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 256 neurons a layer (K = 7168) in place of 64
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 7168.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 256, 2...

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B6: the baseline at each new count, to set beside the correction with no neuron kept (1.56 nats). The bypass lead stays closed only where the gap is large.

**Predictions**

- validation KL far below 1.56 at every count; the smallest gap at 32 a layer, where it is expected near the 1% baseline's 0.557
- the rate 1e-4 is not tuned at this count: the number is a reference for the gap, not a tuned baseline

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.239 against train_kl_window_mean 0.257 over the last 10% of steps (-6.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.255 | 0.435 [-41.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.237 | 0.429 [-44.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.237 | 0.429 [-44.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1000: spike: one training batch at 1.38 nats against a mean of 0.374 before it
- step 1600: output_share_from_bypass at 90% of its final value
- step 1900: re-mixing matrix at 90% of its final change
- step 1950: bypass matrix at 90% of its final norm
- step 2300: spike: one training batch at 1.50 nats against a mean of 0.331 before it
- step 2650: spike: one training batch at 1.62 nats against a mean of 0.321 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.236 nats
- step 5000: kept set never stops changing (final rate 0.178 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.772 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.602 | 0.718 | 7170 | 1.00 | 0.143 | 0.00273 |
| 20 | 0.516 | 0.559 | 7170 | 1.00 | 0.343 | 0.00580 |
| 40 | 0.416 | 0.453 | 7170 | 1.00 | 0.756 | 0.0102 |
| 60 | 0.389 | 0.428 | 7170 | 1.00 | 1.22 | 0.0129 |
| 120 | 0.405 | 0.406 | 7170 | 1.00 | 3.02 | 0.0202 |
| 220 | 0.398 | 0.398 | 7170 | 1.00 | 5.00 | 0.0263 |
| 420 | 0.405 | 0.398 | 7170 | 1.00 | 7.91 | 0.0353 |
| 800 | 0.375 | 0.380 | 7170 | 1.00 | 10.7 | 0.0425 |
| 1450 | 0.374 | 0.366 | 7170 | 1.00 | 14.5 | 0.0527 |
| 2700 | 0.308 | 0.327 | 7170 | 1.00 | 16.9 | 0.0584 |
| 5000 | 0.237 | 0.259 | 7170 | 1.00 | 17.4 | 0.0591 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.487 | 0.330 | 0.183 | 0.0840 | 3.05 | 2.42 |
| 1 | 256 | 0.465 | 0.299 | 0.235 | 0.0726 | 3.27 | 2.68 |
| 2 | 256 | 0.520 | 0.288 | 0.192 | 0.0636 | 3.35 | 2.75 |
| 3 | 256 | 0.568 | 0.249 | 0.184 | 0.0610 | 3.38 | 2.86 |
| 4 | 256 | 0.619 | 0.249 | 0.132 | 0.0573 | 3.32 | 2.92 |
| 5 | 256 | 0.627 | 0.247 | 0.126 | 0.0507 | 3.35 | 2.89 |
| 6 | 256 | 0.673 | 0.236 | 0.0912 | 0.0400 | 3.47 | 2.96 |
| 7 | 256 | 0.661 | 0.226 | 0.113 | 0.0298 | 3.48 | 2.98 |
| 8 | 256 | 0.662 | 0.223 | 0.114 | 0.0260 | 3.51 | 2.98 |
| 9 | 256 | 0.655 | 0.204 | 0.142 | 0.0240 | 3.37 | 3.00 |
| 10 | 256 | 0.619 | 0.186 | 0.195 | 0.0266 | 3.28 | 3.02 |
| 11 | 256 | 0.682 | 0.182 | 0.137 | 0.0185 | 3.33 | 3.00 |
| 12 | 256 | 0.676 | 0.176 | 0.148 | 0.0180 | 3.35 | 3.01 |
| 13 | 256 | 0.681 | 0.180 | 0.139 | 0.0150 | 3.37 | 3.05 |
| 14 | 256 | 0.694 | 0.166 | 0.140 | 0.0164 | 3.34 | 3.10 |
| 15 | 256 | 0.667 | 0.150 | 0.183 | 0.0195 | 3.34 | 3.18 |
| 16 | 256 | 0.741 | 0.113 | 0.145 | 0.0214 | 3.22 | 3.28 |
| 17 | 256 | 0.730 | 0.102 | 0.168 | 0.0160 | 3.33 | 3.33 |
| 18 | 256 | 0.740 | 0.0900 | 0.170 | 0.0143 | 3.32 | 3.35 |
| 19 | 256 | 0.741 | 0.0677 | 0.191 | 0.0165 | 3.20 | 3.42 |
| 20 | 256 | 0.711 | 0.0565 | 0.232 | 0.0125 | 3.16 | 3.43 |
| 21 | 256 | 0.690 | 0.0391 | 0.271 | 0.0108 | 3.08 | 3.39 |
| 22 | 256 | 0.648 | 0.0348 | 0.317 | 0.00781 | 3.17 | 3.33 |
| 23 | 256 | 0.667 | 0.0324 | 0.301 | 0.00875 | 3.29 | 3.32 |
| 24 | 256 | 0.616 | 0.0256 | 0.359 | 0.00838 | 3.34 | 3.35 |
| 25 | 256 | 0.645 | 0.0272 | 0.328 | 0.00996 | 3.36 | 3.45 |
| 26 | 256 | 0.641 | 0.0268 | 0.332 | 0.0174 | 3.19 | 3.53 |
| 27 | 256 | 0.421 | 0.0115 | 0.567 | 0.0344 | 2.56 | 3.35 |

## h. Anomalies

- none flagged
