# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s1

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s1
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: top-k with the correction, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.85% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.708 against train_kl_window_mean 0.739 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.742 | 0.742 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.704 | 0.704 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.704 | 0.704 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1450: output_share_from_bypass at 90% of its final value
- step 1450: spike: one training batch at 3.06 nats against a mean of 1.00 before it
- step 2300: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2800: spike: one training batch at 2.88 nats against a mean of 0.906 before it
- step 4350: best validation_kl on the probe batch: 0.700 nats
- step 4350: spike: one training batch at 2.59 nats against a mean of 0.769 before it
- step 5000: kept set never stops changing (final rate 0.316 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000131)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.80 | - | 896 | 1.00 | 0 | 0 |
| 10 | 5.13 | 5.88 | 896 | 1.00 | 0.252 | 0.00167 |
| 20 | 4.30 | 4.27 | 896 | 1.00 | 0.597 | 0.00356 |
| 40 | 2.21 | 2.46 | 896 | 1.00 | 1.23 | 0.00741 |
| 60 | 1.47 | 1.66 | 896 | 1.00 | 1.88 | 0.00957 |
| 120 | 1.20 | 1.17 | 896 | 1.00 | 3.85 | 0.0121 |
| 220 | 1.08 | 1.16 | 896 | 1.00 | 6.53 | 0.0146 |
| 420 | 0.966 | 0.972 | 896 | 1.00 | 10.4 | 0.0164 |
| 800 | 0.925 | 0.971 | 896 | 1.00 | 15.6 | 0.0197 |
| 1450 | 1.40 | 1.10 | 896 | 1.00 | 23.6 | 0.0295 |
| 2700 | 0.776 | 0.831 | 896 | 1.00 | 29.9 | 0.0293 |
| 5000 | 0.704 | 0.738 | 896 | 1.00 | 31.9 | 0.0306 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.439 | 0.371 | 0.190 | 0.119 | 4.64 | 4.36 |
| 1 | 32.0 | 0.428 | 0.304 | 0.268 | 0.119 | 5.28 | 4.10 |
| 2 | 32.0 | 0.525 | 0.310 | 0.165 | 0.101 | 5.39 | 4.39 |
| 3 | 32.0 | 0.506 | 0.239 | 0.255 | 0.0882 | 5.58 | 4.59 |
| 4 | 32.0 | 0.629 | 0.225 | 0.145 | 0.0822 | 5.87 | 4.49 |
| 5 | 32.0 | 0.658 | 0.218 | 0.124 | 0.0728 | 5.70 | 4.40 |
| 6 | 32.0 | 0.687 | 0.203 | 0.110 | 0.0665 | 5.86 | 4.41 |
| 7 | 32.0 | 0.679 | 0.199 | 0.121 | 0.0544 | 5.49 | 4.42 |
| 8 | 32.0 | 0.690 | 0.190 | 0.120 | 0.0473 | 5.72 | 4.41 |
| 9 | 32.0 | 0.674 | 0.159 | 0.167 | 0.0525 | 5.44 | 4.47 |
| 10 | 32.0 | 0.596 | 0.129 | 0.275 | 0.0506 | 5.41 | 4.63 |
| 11 | 32.0 | 0.688 | 0.144 | 0.168 | 0.0392 | 5.55 | 4.79 |
| 12 | 32.0 | 0.702 | 0.147 | 0.151 | 0.0355 | 5.59 | 4.88 |
| 13 | 32.0 | 0.703 | 0.144 | 0.153 | 0.0300 | 5.62 | 5.00 |
| 14 | 32.0 | 0.721 | 0.132 | 0.148 | 0.0307 | 5.89 | 5.13 |
| 15 | 32.0 | 0.688 | 0.117 | 0.195 | 0.0330 | 5.87 | 5.41 |
| 16 | 32.0 | 0.744 | 0.0801 | 0.175 | 0.0561 | 6.33 | 5.68 |
| 17 | 32.0 | 0.729 | 0.0600 | 0.211 | 0.0344 | 6.44 | 5.68 |
| 18 | 32.0 | 0.723 | 0.0556 | 0.221 | 0.0344 | 6.62 | 5.99 |
| 19 | 32.0 | 0.733 | 0.0406 | 0.227 | 0.0445 | 6.73 | 6.21 |
| 20 | 32.0 | 0.675 | 0.0326 | 0.293 | 0.0364 | 7.03 | 6.90 |
| 21 | 32.0 | 0.672 | 0.0265 | 0.302 | 0.0383 | 7.22 | 7.20 |
| 22 | 32.0 | 0.624 | 0.0229 | 0.353 | 0.0334 | 7.15 | 7.44 |
| 23 | 32.0 | 0.626 | 0.0223 | 0.351 | 0.0282 | 7.37 | 7.45 |
| 24 | 32.0 | 0.532 | 0.0165 | 0.452 | 0.0359 | 6.85 | 7.64 |
| 25 | 32.0 | 0.523 | 0.0151 | 0.462 | 0.0475 | 6.90 | 7.86 |
| 26 | 32.0 | 0.381 | 0.0115 | 0.607 | 0.0711 | 6.13 | 7.90 |
| 27 | 32.0 | 0.425 | 0.00399 | 0.571 | 0.152 | 3.92 | 7.31 |

## h. Anomalies

- none flagged
