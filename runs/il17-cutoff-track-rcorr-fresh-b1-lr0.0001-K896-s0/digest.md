# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s0

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s0
- parent: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: no (active_count 876.8 against K 896.0, -2.1%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.621 against train_kl_window_mean 0.675 over the last 10% of steps (-8.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.678 | 0.717 [-5.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.610 | 0.663 [-7.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.614 | 0.663 [-7.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 876.8 | 896.0 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2050: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 3350: spike: one training batch at 2.16 nats against a mean of 0.780 before it
- step 3550: spike: one training batch at 2.79 nats against a mean of 0.717 before it
- step 3650: spike: one training batch at 3.45 nats against a mean of 0.753 before it
- step 4700: best validation_kl on the probe batch: 0.606 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.312 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000118)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 8.26 | - | 804 | 0.582 | 0 | 0 |
| 10 | 5.58 | 6.27 | 683 | 0.614 | 0.262 | 0.00186 |
| 20 | 4.78 | 5.10 | 814 | 0.686 | 0.576 | 0.00339 |
| 40 | 3.36 | 3.46 | 954 | 0.690 | 1.12 | 0.00644 |
| 60 | 1.81 | 2.26 | 891 | 0.705 | 1.68 | 0.00924 |
| 120 | 1.24 | 1.28 | 845 | 0.701 | 3.48 | 0.0122 |
| 220 | 1.06 | 1.15 | 864 | 0.697 | 5.63 | 0.0137 |
| 420 | 0.921 | 0.972 | 844 | 0.693 | 8.76 | 0.0158 |
| 800 | 0.843 | 0.920 | 843 | 0.704 | 13.4 | 0.0187 |
| 1450 | 0.803 | 0.866 | 888 | 0.716 | 19.2 | 0.0222 |
| 2700 | 0.706 | 0.742 | 866 | 0.714 | 25.3 | 0.0261 |
| 5000 | 0.614 | 0.672 | 877 | 0.700 | 27.5 | 0.0278 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 28.0 | 0.551 | 0.207 | 0.242 | 0.0709 | 1.59 | 1.55 |
| 1 | 32.8 | 0.444 | 0.219 | 0.337 | 0.0563 | 3.20 | 2.75 |
| 2 | 31.8 | 0.557 | 0.238 | 0.206 | 0.0760 | 3.94 | 2.87 |
| 3 | 34.1 | 0.521 | 0.192 | 0.288 | 0.0749 | 3.97 | 3.07 |
| 4 | 33.6 | 0.642 | 0.194 | 0.164 | 0.0770 | 4.29 | 3.07 |
| 5 | 32.2 | 0.680 | 0.184 | 0.135 | 0.0755 | 4.02 | 3.06 |
| 6 | 31.8 | 0.705 | 0.175 | 0.120 | 0.0783 | 4.60 | 3.22 |
| 7 | 30.9 | 0.694 | 0.174 | 0.133 | 0.0547 | 4.78 | 3.35 |
| 8 | 31.1 | 0.707 | 0.165 | 0.129 | 0.0570 | 4.89 | 3.43 |
| 9 | 29.8 | 0.675 | 0.144 | 0.180 | 0.0559 | 4.89 | 3.67 |
| 10 | 30.3 | 0.589 | 0.119 | 0.291 | 0.0610 | 4.83 | 3.85 |
| 11 | 29.0 | 0.679 | 0.139 | 0.182 | 0.0511 | 4.67 | 4.04 |
| 12 | 29.1 | 0.697 | 0.144 | 0.159 | 0.0424 | 4.62 | 4.14 |
| 13 | 29.9 | 0.702 | 0.139 | 0.159 | 0.0365 | 4.81 | 4.26 |
| 14 | 30.9 | 0.720 | 0.126 | 0.154 | 0.0358 | 4.91 | 4.32 |
| 15 | 31.4 | 0.677 | 0.117 | 0.206 | 0.0353 | 4.86 | 4.75 |
| 16 | 31.4 | 0.744 | 0.0767 | 0.179 | 0.0743 | 5.52 | 5.01 |
| 17 | 30.1 | 0.715 | 0.0587 | 0.226 | 0.0411 | 5.77 | 5.07 |
| 18 | 30.7 | 0.714 | 0.0529 | 0.233 | 0.0407 | 5.76 | 5.37 |
| 19 | 31.2 | 0.721 | 0.0392 | 0.240 | 0.0474 | 5.90 | 5.61 |
| 20 | 30.4 | 0.657 | 0.0337 | 0.310 | 0.0385 | 6.54 | 6.65 |
| 21 | 31.8 | 0.661 | 0.0278 | 0.312 | 0.0331 | 6.69 | 6.95 |
| 22 | 31.4 | 0.613 | 0.0243 | 0.363 | 0.0287 | 6.85 | 7.32 |
| 23 | 31.2 | 0.615 | 0.0228 | 0.363 | 0.0220 | 7.02 | 7.30 |
| 24 | 30.3 | 0.518 | 0.0165 | 0.465 | 0.0274 | 6.56 | 7.36 |
| 25 | 32.4 | 0.522 | 0.0144 | 0.464 | 0.0345 | 6.57 | 7.55 |
| 26 | 32.9 | 0.382 | 0.0107 | 0.607 | 0.0518 | 5.82 | 7.51 |
| 27 | 36.5 | 0.416 | 0.00348 | 0.581 | 0.151 | 3.72 | 7.01 |

## h. Anomalies

- none flagged
