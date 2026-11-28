# Digest: il06-topk-rcorr-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 64 neurons a layer (K = 1,792, 2.08% of a layer) in place of 154; the correction at 1e-4, 8 contexts an update, 5,000 updates
- config diff from the parent:
  - eval.matched.target_l0: 4312.0 -> 1792.0
  - trainable.mask.k: [154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 154, 1... -> [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ...

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B3 and B1 (Amendment 1): the baseline at the main count, middle rate, current batch. The reference of the noise pairs and of the batch-level comparison.

**Predictions**

- validation KL at exactly K between the 1% baseline's 0.557 (31 a layer) and the 5% baseline's 0.309 (154 a layer)
- still improving at the end: yes, as at 1% and 5% (under-trained by the amendment's rule)
- of the three rates at this level, 1e-4 is the best or within 3% of the best (it was chosen at 1% and at 5%)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.92% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.435 against train_kl_window_mean 0.440 over the last 10% of steps (-1.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.435 | 0.435 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.429 | 0.429 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.429 | 0.429 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1550: spike: one training batch at 1.44 nats against a mean of 0.576 before it
- step 1600: spike: one training batch at 1.67 nats against a mean of 0.632 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.81 nats against a mean of 0.518 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.429 nats
- step 5000: kept set never stops changing (final rate 0.222 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.26 | 2.26 | 1790 | 1.00 | 0.163 | 0.00369 |
| 20 | 1.65 | 1.77 | 1790 | 1.00 | 0.417 | 0.00845 |
| 40 | 0.994 | 1.09 | 1790 | 1.00 | 0.869 | 0.0158 |
| 60 | 0.871 | 0.954 | 1790 | 1.00 | 1.22 | 0.0185 |
| 120 | 0.766 | 0.761 | 1790 | 1.00 | 2.51 | 0.0245 |
| 220 | 0.679 | 0.692 | 1790 | 1.00 | 4.16 | 0.0297 |
| 420 | 0.655 | 0.628 | 1790 | 1.00 | 6.47 | 0.0372 |
| 800 | 0.597 | 0.615 | 1790 | 1.00 | 9.95 | 0.0469 |
| 1450 | 0.611 | 0.567 | 1790 | 1.00 | 13.7 | 0.0563 |
| 2700 | 0.518 | 0.518 | 1790 | 1.00 | 17.2 | 0.0662 |
| 5000 | 0.429 | 0.448 | 1790 | 1.00 | 18.3 | 0.0705 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.447 | 0.360 | 0.193 | 0.106 | 2.73 | 2.35 |
| 1 | 64.0 | 0.433 | 0.304 | 0.264 | 0.0757 | 2.85 | 2.30 |
| 2 | 64.0 | 0.469 | 0.313 | 0.218 | 0.0839 | 3.07 | 2.52 |
| 3 | 64.0 | 0.533 | 0.261 | 0.206 | 0.0745 | 3.25 | 2.65 |
| 4 | 64.0 | 0.594 | 0.256 | 0.150 | 0.0665 | 3.25 | 2.65 |
| 5 | 64.0 | 0.597 | 0.256 | 0.147 | 0.0591 | 3.23 | 2.58 |
| 6 | 64.0 | 0.652 | 0.245 | 0.104 | 0.0538 | 3.39 | 2.62 |
| 7 | 64.0 | 0.638 | 0.232 | 0.130 | 0.0386 | 3.31 | 2.64 |
| 8 | 64.0 | 0.640 | 0.231 | 0.129 | 0.0323 | 3.35 | 2.62 |
| 9 | 64.0 | 0.625 | 0.212 | 0.163 | 0.0306 | 3.17 | 2.65 |
| 10 | 64.0 | 0.571 | 0.198 | 0.231 | 0.0333 | 3.11 | 2.73 |
| 11 | 64.0 | 0.626 | 0.209 | 0.165 | 0.0295 | 3.17 | 2.77 |
| 12 | 64.0 | 0.623 | 0.203 | 0.174 | 0.0261 | 3.19 | 2.81 |
| 13 | 64.0 | 0.629 | 0.204 | 0.167 | 0.0224 | 3.23 | 2.89 |
| 14 | 64.0 | 0.641 | 0.195 | 0.164 | 0.0244 | 3.23 | 2.95 |
| 15 | 64.0 | 0.605 | 0.179 | 0.215 | 0.0285 | 3.29 | 3.12 |
| 16 | 64.0 | 0.676 | 0.143 | 0.181 | 0.0407 | 3.32 | 3.34 |
| 17 | 64.0 | 0.690 | 0.114 | 0.196 | 0.0283 | 3.65 | 3.42 |
| 18 | 64.0 | 0.685 | 0.111 | 0.204 | 0.0305 | 3.63 | 3.64 |
| 19 | 64.0 | 0.676 | 0.0890 | 0.235 | 0.0422 | 3.64 | 3.86 |
| 20 | 64.0 | 0.645 | 0.0760 | 0.279 | 0.0337 | 3.78 | 4.01 |
| 21 | 64.0 | 0.631 | 0.0563 | 0.313 | 0.0301 | 3.85 | 4.15 |
| 22 | 64.0 | 0.595 | 0.0498 | 0.355 | 0.0247 | 4.00 | 4.19 |
| 23 | 64.0 | 0.618 | 0.0479 | 0.334 | 0.0229 | 4.18 | 4.25 |
| 24 | 64.0 | 0.561 | 0.0382 | 0.401 | 0.0245 | 4.18 | 4.36 |
| 25 | 64.0 | 0.575 | 0.0410 | 0.384 | 0.0314 | 4.28 | 4.56 |
| 26 | 64.0 | 0.576 | 0.0370 | 0.387 | 0.0451 | 4.07 | 4.76 |
| 27 | 64.0 | 0.424 | 0.0149 | 0.561 | 0.0556 | 3.00 | 4.55 |

## h. Anomalies

- none flagged
