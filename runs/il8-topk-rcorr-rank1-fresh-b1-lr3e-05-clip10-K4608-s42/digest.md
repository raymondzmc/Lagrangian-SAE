# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s42

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K4608-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.74% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.542 against train_kl_window_mean 0.601 over the last 10% of steps (-9.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.590 | - | - | 0.542 [+8.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.535 | - | - | 0.488 [+9.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.535 | - | - | 0.478 [+11.8%] |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | 4568 |
| trained numbers (count) | 1209286656 | - | - | 1208549376 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 420: spike: one training batch at 2.66 nats against a mean of 0.867 before it
- step 1250: output_share_from_bypass at 90% of its final value
- step 1650: spike: one training batch at 2.11 nats against a mean of 0.789 before it
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2450: spike: one training batch at 2.73 nats against a mean of 0.735 before it
- step 4900: best validation_kl on the probe batch: 0.533 nats
- step 5000: kept set never stops changing (final rate 0.304 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.50 | - | 4610 | 1.00 | 0 | 0 |
| 10 | 4.05 | 4.53 | 4610 | 1.00 | 0.191 | 0.00394 |
| 20 | 1.28 | 2.42 | 4610 | 1.00 | 0.538 | 0.00906 |
| 40 | 0.844 | 1.10 | 4610 | 1.00 | 1.33 | 0.0151 |
| 60 | 0.840 | 0.954 | 4610 | 1.00 | 2.25 | 0.0183 |
| 120 | 0.814 | 0.965 | 4610 | 1.00 | 5.28 | 0.0269 |
| 220 | 0.848 | 1.06 | 4610 | 1.00 | 8.58 | 0.0328 |
| 420 | 0.822 | 1.06 | 4610 | 1.00 | 12.4 | 0.0372 |
| 800 | 0.813 | 0.868 | 4610 | 1.00 | 17.1 | 0.0436 |
| 1450 | 0.777 | 0.851 | 4610 | 1.00 | 22.2 | 0.0494 |
| 2700 | 0.669 | 0.757 | 4610 | 1.00 | 26.8 | 0.0531 |
| 5000 | 0.535 | 0.595 | 4610 | 1.00 | 27.8 | 0.0525 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.320 | 0.421 | 0.259 | 0.127 | 4.20 | 4.12 |
| 1 | 128 | 0.327 | 0.441 | 0.232 | 0.0337 | 4.36 | 3.64 |
| 2 | 128 | 0.475 | 0.363 | 0.162 | 0.0280 | 4.20 | 3.62 |
| 3 | 128 | 0.526 | 0.319 | 0.154 | 0.0285 | 4.47 | 3.63 |
| 4 | 128 | 0.426 | 0.265 | 0.309 | 0.0377 | 4.61 | 3.78 |
| 5 | 128 | 0.496 | 0.224 | 0.280 | 0.0276 | 4.62 | 3.89 |
| 6 | 128 | 0.547 | 0.211 | 0.242 | 0.0407 | 4.48 | 3.94 |
| 7 | 128 | 0.611 | 0.241 | 0.148 | 0.0244 | 4.54 | 4.00 |
| 8 | 128 | 0.657 | 0.218 | 0.125 | 0.0330 | 4.56 | 4.03 |
| 9 | 128 | 0.638 | 0.220 | 0.142 | 0.0289 | 4.60 | 4.04 |
| 10 | 128 | 0.629 | 0.217 | 0.154 | 0.0330 | 4.58 | 4.03 |
| 11 | 128 | 0.618 | 0.221 | 0.161 | 0.0290 | 4.58 | 4.02 |
| 12 | 128 | 0.628 | 0.207 | 0.165 | 0.0300 | 4.59 | 4.02 |
| 13 | 128 | 0.638 | 0.222 | 0.140 | 0.0293 | 4.68 | 4.01 |
| 14 | 128 | 0.642 | 0.224 | 0.134 | 0.0290 | 4.70 | 4.02 |
| 15 | 128 | 0.660 | 0.230 | 0.110 | 0.0254 | 4.75 | 4.03 |
| 16 | 128 | 0.612 | 0.211 | 0.177 | 0.0247 | 4.72 | 4.05 |
| 17 | 128 | 0.640 | 0.229 | 0.131 | 0.0211 | 4.73 | 4.08 |
| 18 | 128 | 0.679 | 0.222 | 0.0994 | 0.0215 | 4.56 | 4.10 |
| 19 | 128 | 0.654 | 0.181 | 0.165 | 0.0204 | 4.59 | 4.14 |
| 20 | 128 | 0.703 | 0.184 | 0.113 | 0.0173 | 4.75 | 4.16 |
| 21 | 128 | 0.752 | 0.171 | 0.0771 | 0.0191 | 4.71 | 4.21 |
| 22 | 128 | 0.750 | 0.132 | 0.118 | 0.0222 | 4.70 | 4.29 |
| 23 | 128 | 0.731 | 0.102 | 0.167 | 0.0230 | 4.74 | 4.36 |
| 24 | 128 | 0.706 | 0.0797 | 0.214 | 0.0178 | 4.74 | 4.40 |
| 25 | 128 | 0.757 | 0.0746 | 0.169 | 0.0167 | 4.80 | 4.43 |
| 26 | 128 | 0.740 | 0.0651 | 0.195 | 0.0147 | 4.84 | 4.46 |
| 27 | 128 | 0.754 | 0.0582 | 0.188 | 0.0142 | 4.87 | 4.49 |
| 28 | 128 | 0.740 | 0.0458 | 0.214 | 0.0174 | 4.87 | 4.52 |
| 29 | 128 | 0.704 | 0.0375 | 0.258 | 0.0140 | 4.88 | 4.53 |
| 30 | 128 | 0.663 | 0.0309 | 0.306 | 0.0150 | 4.91 | 4.56 |
| 31 | 128 | 0.668 | 0.0273 | 0.304 | 0.0240 | 4.92 | 4.59 |
| 32 | 128 | 0.704 | 0.0270 | 0.269 | 0.0257 | 4.95 | 4.66 |
| 33 | 128 | 0.640 | 0.0219 | 0.338 | 0.0212 | 4.82 | 4.69 |
| 34 | 128 | 0.384 | 0.0138 | 0.602 | 0.0473 | 4.58 | 4.63 |
| 35 | 128 | 0.632 | 0.00564 | 0.362 | 0.0449 | 3.42 | 4.44 |

## h. Anomalies

- the probe took 1050 of 3700 seconds, over the 10% allowed
