# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s0

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s0
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 890.5 against K 896.0, -0.6%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.29% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.512 against train_kl_window_mean 0.520 over the last 10% of steps (-1.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.516 | 0.549 [-6.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.501 | 0.539 [-7.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.503 | 0.539 [-6.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 890.5 | 896.0 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2100: spike: one training batch at 1.26 nats against a mean of 0.624 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 2800: spike: one training batch at 1.44 nats against a mean of 0.601 before it
- step 4900: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.503 nats
- step 5000: kept set never stops changing (final rate 0.230 per 100 steps)
- step 5000: correction_update_to_weight_ratio under 1e-4 from here on

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.45 | - | 1020 | 0.617 | 0 | 0 |
| 10 | 3.06 | 3.47 | 1160 | 0.636 | 0.154 | 0.00372 |
| 20 | 2.40 | 2.47 | 1150 | 0.654 | 0.409 | 0.00894 |
| 40 | 1.34 | 1.51 | 973 | 0.707 | 0.879 | 0.0180 |
| 60 | 1.16 | 1.21 | 894 | 0.706 | 1.27 | 0.0221 |
| 120 | 0.974 | 1.01 | 917 | 0.709 | 2.51 | 0.0279 |
| 220 | 0.843 | 0.854 | 916 | 0.710 | 4.09 | 0.0344 |
| 420 | 0.818 | 0.805 | 917 | 0.721 | 6.76 | 0.0437 |
| 800 | 0.722 | 0.712 | 872 | 0.717 | 9.57 | 0.0523 |
| 1450 | 0.656 | 0.677 | 885 | 0.718 | 13.1 | 0.0625 |
| 2700 | 0.601 | 0.618 | 905 | 0.720 | 17.2 | 0.0736 |
| 5000 | 0.503 | 0.506 | 890 | 0.706 | 18.5 | 0.0793 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.3 | 0.465 | 0.327 | 0.209 | 0.0928 | 2.32 | 1.86 |
| 1 | 33.4 | 0.432 | 0.289 | 0.279 | 0.0738 | 2.60 | 2.07 |
| 2 | 33.2 | 0.453 | 0.319 | 0.228 | 0.0878 | 2.98 | 2.45 |
| 3 | 34.2 | 0.526 | 0.264 | 0.210 | 0.0739 | 3.27 | 2.66 |
| 4 | 32.9 | 0.587 | 0.262 | 0.151 | 0.0732 | 3.32 | 2.65 |
| 5 | 32.2 | 0.577 | 0.267 | 0.157 | 0.0704 | 3.28 | 2.58 |
| 6 | 31.7 | 0.629 | 0.259 | 0.112 | 0.0670 | 3.49 | 2.63 |
| 7 | 31.0 | 0.621 | 0.243 | 0.136 | 0.0478 | 3.43 | 2.66 |
| 8 | 30.6 | 0.615 | 0.246 | 0.139 | 0.0431 | 3.46 | 2.63 |
| 9 | 30.2 | 0.592 | 0.229 | 0.179 | 0.0428 | 3.24 | 2.68 |
| 10 | 30.6 | 0.534 | 0.213 | 0.252 | 0.0428 | 3.18 | 2.78 |
| 11 | 30.7 | 0.575 | 0.236 | 0.189 | 0.0375 | 3.17 | 2.82 |
| 12 | 30.3 | 0.571 | 0.235 | 0.194 | 0.0337 | 3.13 | 2.85 |
| 13 | 30.6 | 0.581 | 0.233 | 0.186 | 0.0290 | 3.22 | 2.93 |
| 14 | 31.4 | 0.590 | 0.223 | 0.187 | 0.0301 | 3.19 | 2.97 |
| 15 | 31.8 | 0.558 | 0.204 | 0.238 | 0.0364 | 3.18 | 3.14 |
| 16 | 31.7 | 0.630 | 0.163 | 0.207 | 0.0510 | 3.31 | 3.35 |
| 17 | 31.1 | 0.657 | 0.123 | 0.219 | 0.0383 | 3.79 | 3.47 |
| 18 | 31.4 | 0.642 | 0.124 | 0.234 | 0.0421 | 3.71 | 3.76 |
| 19 | 31.1 | 0.628 | 0.103 | 0.269 | 0.0543 | 3.77 | 4.05 |
| 20 | 31.8 | 0.595 | 0.0898 | 0.316 | 0.0461 | 3.95 | 4.29 |
| 21 | 31.5 | 0.580 | 0.0694 | 0.350 | 0.0421 | 4.03 | 4.52 |
| 22 | 31.4 | 0.541 | 0.0623 | 0.397 | 0.0333 | 4.14 | 4.64 |
| 23 | 31.0 | 0.565 | 0.0607 | 0.374 | 0.0273 | 4.31 | 4.70 |
| 24 | 31.9 | 0.510 | 0.0482 | 0.442 | 0.0262 | 4.25 | 4.84 |
| 25 | 32.5 | 0.517 | 0.0501 | 0.433 | 0.0306 | 4.33 | 5.09 |
| 26 | 33.9 | 0.515 | 0.0453 | 0.440 | 0.0471 | 4.14 | 5.33 |
| 27 | 33.8 | 0.394 | 0.0168 | 0.589 | 0.0787 | 2.89 | 5.18 |

## h. Anomalies

- none flagged
