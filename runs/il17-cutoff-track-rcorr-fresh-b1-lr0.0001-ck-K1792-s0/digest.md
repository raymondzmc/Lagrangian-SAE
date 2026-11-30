# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-ck-K1792-s0

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-ck-K1792-s0
- parent: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: no (active_count 1763 against K 1792, -1.6%)
- NaN or spike: yes (0 non-finite values, 20 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.32% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.507 against train_kl_window_mean 0.537 over the last 10% of steps (-5.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.535 | 0.535 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.483 | 0.483 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.491 | 0.491 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1763 | 1763 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1450: spike: one training batch at 2.41 nats against a mean of 0.691 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 2450: spike: one training batch at 2.62 nats against a mean of 0.663 before it
- step 3650: spike: one training batch at 4.63 nats against a mean of 0.588 before it
- step 4950: best validation_kl on the probe batch: 0.489 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.293 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000124)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1530 | 0.697 | 0 | 0 |
| 10 | 3.21 | 4.26 | 1960 | 0.692 | 0.255 | 0.00148 |
| 20 | 2.17 | 2.49 | 2080 | 0.691 | 0.640 | 0.00333 |
| 40 | 1.14 | 1.26 | 1890 | 0.718 | 1.33 | 0.00654 |
| 60 | 0.927 | 0.992 | 1780 | 0.729 | 1.86 | 0.00752 |
| 120 | 0.795 | 0.847 | 1740 | 0.723 | 3.83 | 0.00967 |
| 220 | 0.761 | 0.811 | 1740 | 0.723 | 6.55 | 0.0114 |
| 420 | 0.674 | 0.730 | 1750 | 0.728 | 10.4 | 0.0138 |
| 800 | 0.653 | 0.708 | 1750 | 0.738 | 15.8 | 0.0167 |
| 1450 | 0.701 | 0.727 | 1800 | 0.745 | 23.1 | 0.0216 |
| 2700 | 0.618 | 0.600 | 1740 | 0.736 | 29.1 | 0.0250 |
| 5000 | 0.491 | 0.550 | 1760 | 0.728 | 30.8 | 0.0256 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 56.3 | 0.548 | 0.225 | 0.227 | 0.0669 | 2.04 | 2.11 |
| 1 | 66.9 | 0.452 | 0.240 | 0.308 | 0.0561 | 4.50 | 3.73 |
| 2 | 66.3 | 0.554 | 0.260 | 0.187 | 0.0755 | 5.44 | 4.19 |
| 3 | 69.5 | 0.530 | 0.204 | 0.266 | 0.0711 | 5.46 | 4.21 |
| 4 | 69.0 | 0.640 | 0.205 | 0.155 | 0.0669 | 5.69 | 4.19 |
| 5 | 65.2 | 0.683 | 0.194 | 0.122 | 0.0704 | 5.17 | 4.16 |
| 6 | 64.5 | 0.712 | 0.182 | 0.106 | 0.0639 | 5.71 | 4.28 |
| 7 | 63.1 | 0.699 | 0.179 | 0.122 | 0.0532 | 5.64 | 4.36 |
| 8 | 62.5 | 0.713 | 0.169 | 0.117 | 0.0486 | 5.71 | 4.36 |
| 9 | 61.7 | 0.690 | 0.145 | 0.166 | 0.0532 | 5.69 | 4.53 |
| 10 | 61.0 | 0.618 | 0.115 | 0.267 | 0.0531 | 5.51 | 4.68 |
| 11 | 58.3 | 0.711 | 0.129 | 0.160 | 0.0453 | 5.56 | 4.79 |
| 12 | 58.2 | 0.726 | 0.133 | 0.141 | 0.0386 | 5.61 | 4.90 |
| 13 | 59.5 | 0.731 | 0.128 | 0.142 | 0.0350 | 5.73 | 4.99 |
| 14 | 62.4 | 0.754 | 0.114 | 0.133 | 0.0333 | 5.66 | 5.05 |
| 15 | 62.3 | 0.717 | 0.104 | 0.178 | 0.0337 | 5.60 | 5.34 |
| 16 | 64.1 | 0.782 | 0.0667 | 0.151 | 0.0614 | 5.96 | 5.54 |
| 17 | 61.2 | 0.748 | 0.0526 | 0.200 | 0.0341 | 6.08 | 5.60 |
| 18 | 61.4 | 0.752 | 0.0460 | 0.202 | 0.0343 | 6.07 | 5.71 |
| 19 | 62.7 | 0.764 | 0.0327 | 0.204 | 0.0401 | 6.14 | 5.89 |
| 20 | 60.7 | 0.705 | 0.0273 | 0.268 | 0.0305 | 6.57 | 6.65 |
| 21 | 63.0 | 0.707 | 0.0214 | 0.271 | 0.0261 | 6.68 | 6.76 |
| 22 | 62.6 | 0.666 | 0.0188 | 0.315 | 0.0212 | 6.87 | 7.07 |
| 23 | 61.1 | 0.661 | 0.0178 | 0.321 | 0.0166 | 7.03 | 7.07 |
| 24 | 60.5 | 0.572 | 0.0137 | 0.414 | 0.0193 | 6.78 | 7.15 |
| 25 | 62.9 | 0.569 | 0.0123 | 0.418 | 0.0266 | 6.90 | 7.25 |
| 26 | 64.2 | 0.423 | 0.0101 | 0.567 | 0.0480 | 6.38 | 7.29 |
| 27 | 71.6 | 0.447 | 0.00405 | 0.549 | 0.0959 | 4.61 | 6.88 |

## h. Anomalies

- none flagged
