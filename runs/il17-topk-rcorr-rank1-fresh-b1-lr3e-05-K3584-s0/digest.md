# Digest: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s0

## a. Header

- run: il17-topk-rcorr-rank1-fresh-b1-lr3e-05-K3584-s0
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s0
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.33% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.401 against train_kl_window_mean 0.415 over the last 10% of steps (-3.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.416 | - | - | 0.365 [+13.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.401 | - | - | 0.334 [+20.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.401 | - | - | 0.333 [+20.3%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | - | - | 3555 |
| trained numbers (count) | 235397120 | - | - | 235110400 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 480: spike: one training batch at 2.69 nats against a mean of 0.601 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2200: spike: one training batch at 1.15 nats against a mean of 0.466 before it
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3500: correction_update_to_weight_ratio under 1e-4 from here on
- step 4300: best validation_kl on the probe batch: 0.398 nats
- step 4350: spike: one training batch at 1.01 nats against a mean of 0.413 before it
- step 5000: kept set never stops changing (final rate 0.238 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.34 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.96 | 2.78 | 3580 | 1.00 | 0.0779 | 0.000411 |
| 20 | 1.61 | 1.93 | 3580 | 1.00 | 0.222 | 0.00120 |
| 40 | 1.17 | 1.44 | 3580 | 1.00 | 0.507 | 0.00249 |
| 60 | 0.865 | 1.23 | 3580 | 1.00 | 0.734 | 0.00342 |
| 120 | 0.698 | 0.850 | 3580 | 1.00 | 1.35 | 0.00513 |
| 220 | 0.604 | 0.677 | 3580 | 1.00 | 2.12 | 0.00622 |
| 420 | 0.553 | 0.588 | 3580 | 1.00 | 3.34 | 0.00778 |
| 800 | 0.501 | 0.552 | 3580 | 1.00 | 4.80 | 0.00878 |
| 1450 | 0.469 | 0.506 | 3580 | 1.00 | 6.67 | 0.0103 |
| 2700 | 0.446 | 0.442 | 3580 | 1.00 | 8.74 | 0.0117 |
| 5000 | 0.401 | 0.415 | 3580 | 1.00 | 9.45 | 0.0123 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.644 | 0.0950 | 0.261 | 0.0531 | 0.538 | 0.503 |
| 1 | 128 | 0.475 | 0.119 | 0.406 | 0.0398 | 0.940 | 0.896 |
| 2 | 128 | 0.607 | 0.138 | 0.254 | 0.0518 | 1.47 | 1.22 |
| 3 | 128 | 0.539 | 0.104 | 0.357 | 0.0530 | 1.46 | 1.30 |
| 4 | 128 | 0.667 | 0.112 | 0.221 | 0.0513 | 1.57 | 1.26 |
| 5 | 128 | 0.727 | 0.107 | 0.166 | 0.0489 | 1.45 | 1.24 |
| 6 | 128 | 0.760 | 0.101 | 0.139 | 0.0472 | 1.63 | 1.29 |
| 7 | 128 | 0.741 | 0.103 | 0.156 | 0.0407 | 1.58 | 1.32 |
| 8 | 128 | 0.760 | 0.0955 | 0.144 | 0.0330 | 1.62 | 1.33 |
| 9 | 128 | 0.719 | 0.0824 | 0.199 | 0.0313 | 1.60 | 1.37 |
| 10 | 128 | 0.626 | 0.0641 | 0.310 | 0.0304 | 1.60 | 1.40 |
| 11 | 128 | 0.746 | 0.0694 | 0.184 | 0.0243 | 1.54 | 1.40 |
| 12 | 128 | 0.766 | 0.0755 | 0.159 | 0.0232 | 1.56 | 1.46 |
| 13 | 128 | 0.769 | 0.0722 | 0.159 | 0.0174 | 1.61 | 1.47 |
| 14 | 128 | 0.790 | 0.0648 | 0.145 | 0.0163 | 1.55 | 1.48 |
| 15 | 128 | 0.744 | 0.0628 | 0.193 | 0.0183 | 1.63 | 1.61 |
| 16 | 128 | 0.812 | 0.0378 | 0.150 | 0.0267 | 1.83 | 1.67 |
| 17 | 128 | 0.746 | 0.0284 | 0.225 | 0.0143 | 1.90 | 1.67 |
| 18 | 128 | 0.755 | 0.0236 | 0.222 | 0.0149 | 1.91 | 1.71 |
| 19 | 128 | 0.761 | 0.0159 | 0.223 | 0.0181 | 1.96 | 1.76 |
| 20 | 128 | 0.701 | 0.0128 | 0.286 | 0.0133 | 2.18 | 2.04 |
| 21 | 128 | 0.703 | 0.00992 | 0.287 | 0.0109 | 2.23 | 2.12 |
| 22 | 128 | 0.662 | 0.00847 | 0.330 | 0.0101 | 2.34 | 2.26 |
| 23 | 128 | 0.666 | 0.00775 | 0.326 | 0.00888 | 2.41 | 2.26 |
| 24 | 128 | 0.583 | 0.00566 | 0.411 | 0.0111 | 2.31 | 2.29 |
| 25 | 128 | 0.591 | 0.00479 | 0.404 | 0.0179 | 2.35 | 2.34 |
| 26 | 128 | 0.477 | 0.00371 | 0.519 | 0.0258 | 2.23 | 2.38 |
| 27 | 128 | 0.404 | 0.00111 | 0.595 | 0.0250 | 1.58 | 2.25 |

## h. Anomalies

- none flagged
