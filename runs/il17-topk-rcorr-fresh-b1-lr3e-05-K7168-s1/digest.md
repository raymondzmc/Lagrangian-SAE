# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s1

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s1
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: top-k with the correction, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.298 against train_kl_window_mean 0.301 over the last 10% of steps (-0.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.297 | 0.297 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.299 | 0.299 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.299 | 0.299 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1900: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 0.770 nats against a mean of 0.337 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2750: spike: one training batch at 1.04 nats against a mean of 0.327 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4650: best validation_kl on the probe batch: 0.293 nats
- step 4850: spike: one training batch at 0.743 nats against a mean of 0.296 before it
- step 5000: kept set never stops changing (final rate 0.214 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.14 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.936 | 1.32 | 7170 | 1.00 | 0.0797 | 0.000418 |
| 20 | 0.819 | 0.884 | 7170 | 1.00 | 0.220 | 0.00109 |
| 40 | 0.553 | 0.667 | 7170 | 1.00 | 0.467 | 0.00209 |
| 60 | 0.509 | 0.551 | 7170 | 1.00 | 0.720 | 0.00294 |
| 120 | 0.435 | 0.444 | 7170 | 1.00 | 1.51 | 0.00437 |
| 220 | 0.394 | 0.418 | 7170 | 1.00 | 2.54 | 0.00567 |
| 420 | 0.377 | 0.369 | 7170 | 1.00 | 4.01 | 0.00699 |
| 800 | 0.361 | 0.366 | 7170 | 1.00 | 6.00 | 0.00852 |
| 1450 | 0.339 | 0.351 | 7170 | 1.00 | 8.30 | 0.0101 |
| 2700 | 0.320 | 0.327 | 7170 | 1.00 | 10.4 | 0.0115 |
| 5000 | 0.299 | 0.297 | 7170 | 1.00 | 11.0 | 0.0120 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.602 | 0.166 | 0.232 | 0.0435 | 1.65 | 1.58 |
| 1 | 256 | 0.499 | 0.132 | 0.369 | 0.0310 | 1.86 | 1.66 |
| 2 | 256 | 0.630 | 0.142 | 0.228 | 0.0411 | 2.01 | 1.70 |
| 3 | 256 | 0.555 | 0.109 | 0.336 | 0.0448 | 1.98 | 1.74 |
| 4 | 256 | 0.671 | 0.121 | 0.207 | 0.0420 | 2.03 | 1.74 |
| 5 | 256 | 0.731 | 0.114 | 0.155 | 0.0434 | 1.95 | 1.75 |
| 6 | 256 | 0.755 | 0.112 | 0.133 | 0.0375 | 2.04 | 1.81 |
| 7 | 256 | 0.740 | 0.111 | 0.148 | 0.0311 | 2.03 | 1.85 |
| 8 | 256 | 0.755 | 0.107 | 0.138 | 0.0267 | 2.09 | 1.86 |
| 9 | 256 | 0.718 | 0.0926 | 0.189 | 0.0231 | 2.03 | 1.90 |
| 10 | 256 | 0.643 | 0.0692 | 0.288 | 0.0222 | 2.05 | 1.93 |
| 11 | 256 | 0.757 | 0.0743 | 0.169 | 0.0171 | 2.07 | 1.94 |
| 12 | 256 | 0.781 | 0.0750 | 0.144 | 0.0178 | 2.10 | 1.96 |
| 13 | 256 | 0.782 | 0.0738 | 0.144 | 0.0127 | 2.13 | 1.98 |
| 14 | 256 | 0.804 | 0.0665 | 0.130 | 0.0120 | 2.12 | 2.01 |
| 15 | 256 | 0.768 | 0.0601 | 0.172 | 0.0127 | 2.14 | 2.06 |
| 16 | 256 | 0.828 | 0.0360 | 0.136 | 0.0163 | 2.15 | 2.10 |
| 17 | 256 | 0.769 | 0.0278 | 0.203 | 0.00901 | 2.22 | 2.09 |
| 18 | 256 | 0.778 | 0.0236 | 0.198 | 0.00977 | 2.20 | 2.11 |
| 19 | 256 | 0.786 | 0.0156 | 0.198 | 0.0106 | 2.18 | 2.12 |
| 20 | 256 | 0.729 | 0.0112 | 0.259 | 0.00746 | 2.21 | 2.12 |
| 21 | 256 | 0.726 | 0.00848 | 0.265 | 0.00517 | 2.23 | 2.12 |
| 22 | 256 | 0.685 | 0.00672 | 0.308 | 0.00407 | 2.23 | 2.13 |
| 23 | 256 | 0.695 | 0.00618 | 0.299 | 0.00398 | 2.27 | 2.12 |
| 24 | 256 | 0.616 | 0.00436 | 0.380 | 0.00595 | 2.25 | 2.12 |
| 25 | 256 | 0.629 | 0.00364 | 0.367 | 0.0110 | 2.25 | 2.14 |
| 26 | 256 | 0.515 | 0.00293 | 0.482 | 0.0140 | 2.15 | 2.15 |
| 27 | 256 | 0.421 | 0.000941 | 0.578 | 0.0137 | 1.55 | 2.03 |

## h. Anomalies

- none flagged
