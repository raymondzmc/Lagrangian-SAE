# Digest: il06-none-rcorr-K0-s42

## a. Header

- run: il06-none-rcorr-K0-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 0 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: no neuron is kept in any layer (every neuron at its mean); the correction trains as in the baseline
- config diff from the parent:
  - eval.matched.target_l0: 4312.0 -> 0.0
  - trainable.mask.k: [154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 1... -> [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,...

## b. Hypothesis and predictions

**Hypothesis**

Tests B: how far the correction gets with no neurons at all. Each MLP becomes a linear map of its input plus a constant.

**Predictions**

- B true: validation KL within a factor of 2 of the 5% baseline's (about 0.31 nats); the neurons then add little and which ones are kept can matter little
- B false: KL above 1 nat, so the kept neurons carry most of the baseline's quality
- output_share_from_kept_neurons is 0 in every layer; single_layer_fvu shows which layers a linear map replaces well

## c. Health flags

- reached the count: yes (active_count 0.0 against K 0.0, -)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.52% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.53 against train_kl_window_mean 1.57 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.56 | 0.309 [+404.4%] | 0.611 [+155.4%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.52 | 0.294 [+417.7%] | 0.590 [+158.3%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 1.52 | 0.294 [+417.7%] | 0.600 [+154.0%] | - |
| active_count, final step (neurons per token; nearer K is better) | 0.0 | 4312 | 4232 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 10: kept set changes by under 0.001 per 100 steps from here on
- step 1550: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2900: bypass matrix at 90% of its final norm
- step 4750: best validation_kl on the probe batch: 1.52 nats
- step 4900: correction_update_to_weight_ratio under 1e-4 from here on

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 8.34 | - | 0 | 0 | 0 | 0 |
| 10 | 6.05 | 6.99 | 0 | 0 | 0.178 | 0.0161 |
| 20 | 5.32 | 5.53 | 0 | 0 | 0.471 | 0.0395 |
| 40 | 4.98 | 4.90 | 0 | 0 | 0.948 | 0.0747 |
| 60 | 4.80 | 4.83 | 0 | 0 | 1.23 | 0.0880 |
| 120 | 4.14 | 4.07 | 0 | 0 | 1.79 | 0.104 |
| 220 | 3.25 | 2.97 | 0 | 0 | 2.22 | 0.130 |
| 420 | 2.60 | 2.44 | 0 | 0 | 2.85 | 0.154 |
| 800 | 2.19 | 2.18 | 0 | 0 | 3.84 | 0.181 |
| 1450 | 1.93 | 1.92 | 0 | 0 | 5.04 | 0.204 |
| 2700 | 1.70 | 1.71 | 0 | 0 | 6.29 | 0.222 |
| 5000 | 1.52 | 1.58 | 0 | 0 | 6.87 | 0.227 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 1.65e-07 | 0.778 | 0.222 | 1.95 | 1.03 | 3.68 |
| 1 | 0 | 2.16e-07 | 0.687 | 0.313 | 0.395 | 0.933 | 3.26 |
| 2 | 0 | 1.42e-07 | 0.688 | 0.312 | 4.48 | 1.54 | 3.10 |
| 3 | 0 | 1.49e-07 | 0.707 | 0.293 | 0.288 | 1.08 | 3.14 |
| 4 | 0 | 1.75e-07 | 0.739 | 0.261 | 0.295 | 1.06 | 3.06 |
| 5 | 0 | 1.69e-07 | 0.735 | 0.265 | 0.182 | 1.16 | 3.07 |
| 6 | 0 | 1.57e-07 | 0.784 | 0.216 | 0.169 | 1.33 | 3.22 |
| 7 | 0 | 2.10e-07 | 0.737 | 0.263 | 0.139 | 1.32 | 3.26 |
| 8 | 0 | 1.72e-07 | 0.744 | 0.256 | 0.105 | 1.30 | 3.36 |
| 9 | 0 | 2.44e-07 | 0.677 | 0.323 | 0.103 | 1.18 | 3.53 |
| 10 | 0 | 2.00e-07 | 0.543 | 0.457 | 0.119 | 1.20 | 3.53 |
| 11 | 0 | 1.78e-07 | 0.621 | 0.379 | 0.0742 | 1.56 | 3.63 |
| 12 | 0 | 1.88e-07 | 0.658 | 0.342 | 0.0679 | 1.36 | 3.63 |
| 13 | 0 | 1.87e-07 | 0.630 | 0.370 | 0.0560 | 1.43 | 3.62 |
| 14 | 0 | 2.13e-07 | 0.635 | 0.365 | 0.0656 | 1.42 | 3.59 |
| 15 | 0 | 2.65e-07 | 0.554 | 0.446 | 0.0765 | 1.38 | 3.81 |
| 16 | 0 | 3.19e-07 | 0.493 | 0.507 | 0.140 | 1.31 | 4.02 |
| 17 | 0 | 3.13e-07 | 0.403 | 0.597 | 0.101 | 1.18 | 4.27 |
| 18 | 0 | 2.93e-07 | 0.376 | 0.623 | 0.108 | 1.26 | 4.59 |
| 19 | 0 | 3.37e-07 | 0.306 | 0.694 | 0.185 | 1.30 | 5.17 |
| 20 | 0 | 4.28e-07 | 0.244 | 0.756 | 0.187 | 1.25 | 5.63 |
| 21 | 0 | 4.82e-07 | 0.179 | 0.821 | 0.211 | 1.36 | 6.09 |
| 22 | 0 | 4.63e-07 | 0.148 | 0.852 | 0.173 | 1.50 | 6.25 |
| 23 | 0 | 5.04e-07 | 0.150 | 0.850 | 0.157 | 1.45 | 6.33 |
| 24 | 0 | 7.16e-07 | 0.112 | 0.888 | 0.143 | 1.29 | 6.65 |
| 25 | 0 | 3.82e-07 | 0.125 | 0.875 | 0.128 | 1.39 | 7.09 |
| 26 | 0 | 5.49e-07 | 0.112 | 0.888 | 0.229 | 1.36 | 7.71 |
| 27 | 0 | 6.20e-07 | 0.0436 | 0.956 | 0.481 | 1.15 | 8.60 |

## h. Anomalies

- layer 2 alone costs 4.48 nats, 28.6 times the median layer
- layers whose output is more than half bypass: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
