# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s1

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s1
- parent: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: no (active_count 7053 against K 7168, -1.6%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.23% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.259 against train_kl_window_mean 0.270 over the last 10% of steps (-4.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.266 | 0.297 [-10.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.250 | 0.299 [-16.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.257 | 0.299 [-14.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7053 | 7168 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 30: spike: one training batch at 1.98 nats against a mean of 0.800 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 0.745 nats against a mean of 0.308 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.255 nats
- step 4850: spike: one training batch at 1.06 nats against a mean of 0.269 before it
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.222 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.30 | - | 6930 | 0.764 | 0 | 0 |
| 10 | 0.859 | 1.32 | 7410 | 0.763 | 0.0880 | 0.000499 |
| 20 | 0.727 | 0.800 | 7640 | 0.759 | 0.237 | 0.00121 |
| 40 | 0.519 | 0.619 | 7170 | 0.764 | 0.526 | 0.00229 |
| 60 | 0.452 | 0.499 | 7200 | 0.767 | 0.787 | 0.00314 |
| 120 | 0.402 | 0.410 | 7090 | 0.772 | 1.72 | 0.00497 |
| 220 | 0.376 | 0.376 | 7030 | 0.770 | 2.63 | 0.00595 |
| 420 | 0.328 | 0.337 | 7100 | 0.770 | 3.98 | 0.00712 |
| 800 | 0.321 | 0.337 | 7070 | 0.771 | 5.94 | 0.00864 |
| 1450 | 0.302 | 0.317 | 7110 | 0.771 | 8.13 | 0.0101 |
| 2700 | 0.285 | 0.297 | 7110 | 0.768 | 10.2 | 0.0115 |
| 5000 | 0.257 | 0.267 | 7050 | 0.762 | 10.8 | 0.0119 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 239 | 0.619 | 0.144 | 0.237 | 0.0332 | 1.38 | 1.25 |
| 1 | 260 | 0.501 | 0.129 | 0.370 | 0.0267 | 1.74 | 1.56 |
| 2 | 259 | 0.630 | 0.139 | 0.230 | 0.0339 | 1.98 | 1.65 |
| 3 | 269 | 0.553 | 0.107 | 0.339 | 0.0378 | 1.92 | 1.72 |
| 4 | 271 | 0.670 | 0.119 | 0.211 | 0.0350 | 1.98 | 1.71 |
| 5 | 258 | 0.728 | 0.114 | 0.158 | 0.0417 | 1.92 | 1.71 |
| 6 | 253 | 0.753 | 0.112 | 0.136 | 0.0399 | 2.01 | 1.75 |
| 7 | 249 | 0.738 | 0.110 | 0.152 | 0.0347 | 2.00 | 1.78 |
| 8 | 245 | 0.753 | 0.106 | 0.141 | 0.0292 | 2.06 | 1.80 |
| 9 | 244 | 0.716 | 0.0913 | 0.192 | 0.0274 | 2.01 | 1.84 |
| 10 | 245 | 0.640 | 0.0681 | 0.291 | 0.0245 | 2.01 | 1.86 |
| 11 | 244 | 0.754 | 0.0738 | 0.172 | 0.0211 | 2.00 | 1.86 |
| 12 | 242 | 0.779 | 0.0748 | 0.146 | 0.0217 | 2.03 | 1.89 |
| 13 | 246 | 0.782 | 0.0733 | 0.145 | 0.0154 | 2.04 | 1.91 |
| 14 | 251 | 0.804 | 0.0644 | 0.131 | 0.0141 | 2.04 | 1.93 |
| 15 | 248 | 0.766 | 0.0594 | 0.174 | 0.0145 | 2.06 | 2.01 |
| 16 | 252 | 0.826 | 0.0361 | 0.137 | 0.0194 | 2.11 | 2.06 |
| 17 | 244 | 0.767 | 0.0273 | 0.206 | 0.0110 | 2.17 | 2.03 |
| 18 | 248 | 0.776 | 0.0231 | 0.200 | 0.0110 | 2.16 | 2.05 |
| 19 | 251 | 0.785 | 0.0155 | 0.199 | 0.0120 | 2.14 | 2.07 |
| 20 | 247 | 0.728 | 0.0115 | 0.260 | 0.00793 | 2.18 | 2.13 |
| 21 | 252 | 0.725 | 0.00874 | 0.267 | 0.00557 | 2.20 | 2.13 |
| 22 | 254 | 0.683 | 0.00698 | 0.310 | 0.00355 | 2.21 | 2.15 |
| 23 | 250 | 0.692 | 0.00648 | 0.301 | 0.00280 | 2.26 | 2.14 |
| 24 | 249 | 0.612 | 0.00455 | 0.383 | 0.00350 | 2.21 | 2.13 |
| 25 | 255 | 0.627 | 0.00383 | 0.369 | 0.00461 | 2.22 | 2.15 |
| 26 | 258 | 0.515 | 0.00296 | 0.482 | 0.00770 | 2.09 | 2.13 |
| 27 | 267 | 0.415 | 0.000971 | 0.584 | 0.00846 | 1.51 | 2.01 |

## h. Anomalies

- none flagged
