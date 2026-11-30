# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s1

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s1
- parent: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: no (active_count 866.7 against K 896.0, -3.3%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.91% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.685 against train_kl_window_mean 0.690 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.688 | 0.742 [-7.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.667 | 0.704 [-5.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.688 | 0.704 [-2.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 866.7 | 896.0 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2150: spike: one training batch at 3.40 nats against a mean of 0.829 before it
- step 2350: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2550: spike: one training batch at 2.40 nats against a mean of 0.814 before it
- step 2600: bypass matrix at 90% of its final norm
- step 2800: spike: one training batch at 2.53 nats against a mean of 0.881 before it
- step 4650: best validation_kl on the probe batch: 0.673 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.290 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000127)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 8.14 | - | 829 | 0.589 | 0 | 0 |
| 10 | 5.48 | 6.03 | 757 | 0.653 | 0.255 | 0.00187 |
| 20 | 4.35 | 4.78 | 976 | 0.681 | 0.574 | 0.00342 |
| 40 | 2.80 | 3.27 | 957 | 0.690 | 1.15 | 0.00665 |
| 60 | 1.66 | 1.97 | 894 | 0.705 | 1.75 | 0.00951 |
| 120 | 1.21 | 1.18 | 845 | 0.699 | 3.55 | 0.0120 |
| 220 | 1.03 | 1.13 | 882 | 0.705 | 5.98 | 0.0145 |
| 420 | 0.921 | 0.928 | 842 | 0.701 | 9.36 | 0.0162 |
| 800 | 0.850 | 0.882 | 851 | 0.710 | 14.0 | 0.0190 |
| 1450 | 0.868 | 0.848 | 879 | 0.707 | 19.8 | 0.0221 |
| 2700 | 0.754 | 0.783 | 878 | 0.713 | 26.8 | 0.0271 |
| 5000 | 0.688 | 0.689 | 867 | 0.705 | 28.9 | 0.0291 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 28.5 | 0.502 | 0.277 | 0.221 | 0.110 | 2.68 | 2.75 |
| 1 | 33.4 | 0.429 | 0.266 | 0.305 | 0.0818 | 4.03 | 3.61 |
| 2 | 32.5 | 0.551 | 0.267 | 0.182 | 0.0813 | 4.56 | 3.56 |
| 3 | 33.9 | 0.524 | 0.205 | 0.271 | 0.0674 | 4.51 | 3.58 |
| 4 | 33.8 | 0.644 | 0.202 | 0.154 | 0.0724 | 4.88 | 3.56 |
| 5 | 32.6 | 0.679 | 0.193 | 0.128 | 0.0767 | 4.73 | 3.50 |
| 6 | 31.7 | 0.696 | 0.189 | 0.115 | 0.0789 | 5.06 | 3.71 |
| 7 | 31.1 | 0.685 | 0.187 | 0.128 | 0.0524 | 5.06 | 3.84 |
| 8 | 31.5 | 0.702 | 0.174 | 0.123 | 0.0579 | 5.25 | 3.81 |
| 9 | 30.6 | 0.677 | 0.149 | 0.175 | 0.0568 | 4.93 | 3.95 |
| 10 | 31.1 | 0.595 | 0.123 | 0.282 | 0.0616 | 4.93 | 4.12 |
| 11 | 30.1 | 0.686 | 0.138 | 0.176 | 0.0498 | 5.03 | 4.28 |
| 12 | 29.3 | 0.701 | 0.141 | 0.157 | 0.0430 | 4.98 | 4.32 |
| 13 | 29.1 | 0.701 | 0.139 | 0.160 | 0.0369 | 4.96 | 4.41 |
| 14 | 30.4 | 0.723 | 0.127 | 0.151 | 0.0363 | 5.07 | 4.55 |
| 15 | 30.6 | 0.683 | 0.115 | 0.202 | 0.0368 | 5.05 | 4.88 |
| 16 | 31.4 | 0.751 | 0.0746 | 0.174 | 0.0741 | 5.69 | 5.07 |
| 17 | 29.4 | 0.722 | 0.0564 | 0.221 | 0.0421 | 5.91 | 5.09 |
| 18 | 29.9 | 0.716 | 0.0535 | 0.231 | 0.0407 | 5.79 | 5.55 |
| 19 | 30.4 | 0.726 | 0.0392 | 0.235 | 0.0477 | 6.07 | 5.71 |
| 20 | 29.6 | 0.657 | 0.0345 | 0.308 | 0.0386 | 6.63 | 6.84 |
| 21 | 30.6 | 0.657 | 0.0285 | 0.315 | 0.0334 | 6.84 | 7.16 |
| 22 | 29.6 | 0.605 | 0.0250 | 0.370 | 0.0301 | 6.96 | 7.51 |
| 23 | 29.5 | 0.608 | 0.0242 | 0.367 | 0.0234 | 7.16 | 7.50 |
| 24 | 29.0 | 0.516 | 0.0174 | 0.467 | 0.0282 | 6.53 | 7.60 |
| 25 | 30.4 | 0.512 | 0.0153 | 0.473 | 0.0345 | 6.76 | 7.75 |
| 26 | 31.6 | 0.376 | 0.0110 | 0.613 | 0.0523 | 6.04 | 7.71 |
| 27 | 34.9 | 0.417 | 0.00365 | 0.579 | 0.144 | 4.08 | 7.36 |

## h. Anomalies

- none flagged
