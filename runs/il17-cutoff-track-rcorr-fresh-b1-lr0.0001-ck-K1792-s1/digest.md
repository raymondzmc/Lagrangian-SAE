# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-ck-K1792-s1

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-ck-K1792-s1
- parent: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: no (active_count 1765 against K 1792, -1.5%)
- NaN or spike: yes (0 non-finite values, 26 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.11% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.505 against train_kl_window_mean 0.551 over the last 10% of steps (-8.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.545 | 0.545 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.500 | 0.500 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.509 | 0.509 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1765 | 1765 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1050: spike: one training batch at 3.45 nats against a mean of 0.716 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 2.89 nats against a mean of 0.683 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 2850: spike: one training batch at 2.62 nats against a mean of 0.651 before it
- step 4700: best validation_kl on the probe batch: 0.495 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.267 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000128)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1550 | 0.706 | 0 | 0 |
| 10 | 3.02 | 3.77 | 2180 | 0.670 | 0.269 | 0.00169 |
| 20 | 1.61 | 2.21 | 2070 | 0.699 | 0.676 | 0.00362 |
| 40 | 1.13 | 1.26 | 1830 | 0.727 | 1.40 | 0.00696 |
| 60 | 0.980 | 1.10 | 1740 | 0.728 | 1.99 | 0.00822 |
| 120 | 0.814 | 0.814 | 1720 | 0.721 | 4.12 | 0.0101 |
| 220 | 0.743 | 0.805 | 1740 | 0.733 | 6.99 | 0.0121 |
| 420 | 0.692 | 0.701 | 1740 | 0.736 | 11.0 | 0.0145 |
| 800 | 0.734 | 0.762 | 1770 | 0.745 | 17.0 | 0.0187 |
| 1450 | 0.723 | 0.728 | 1760 | 0.741 | 24.5 | 0.0230 |
| 2700 | 0.577 | 0.634 | 1790 | 0.744 | 30.4 | 0.0259 |
| 5000 | 0.509 | 0.551 | 1760 | 0.732 | 32.1 | 0.0269 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.5 | 0.501 | 0.293 | 0.207 | 0.0847 | 3.52 | 3.20 |
| 1 | 67.5 | 0.456 | 0.252 | 0.291 | 0.0579 | 5.05 | 3.97 |
| 2 | 66.2 | 0.551 | 0.278 | 0.171 | 0.0786 | 5.80 | 4.45 |
| 3 | 69.3 | 0.526 | 0.216 | 0.258 | 0.0736 | 5.56 | 4.50 |
| 4 | 69.5 | 0.637 | 0.213 | 0.150 | 0.0734 | 5.80 | 4.48 |
| 5 | 65.5 | 0.677 | 0.202 | 0.121 | 0.0712 | 5.60 | 4.46 |
| 6 | 63.4 | 0.699 | 0.194 | 0.107 | 0.0693 | 5.95 | 4.53 |
| 7 | 62.3 | 0.691 | 0.190 | 0.119 | 0.0507 | 5.73 | 4.60 |
| 8 | 62.6 | 0.704 | 0.181 | 0.115 | 0.0526 | 5.86 | 4.64 |
| 9 | 62.4 | 0.687 | 0.152 | 0.161 | 0.0516 | 5.88 | 4.75 |
| 10 | 61.7 | 0.615 | 0.121 | 0.264 | 0.0526 | 5.70 | 4.88 |
| 11 | 60.6 | 0.713 | 0.132 | 0.154 | 0.0443 | 5.82 | 4.99 |
| 12 | 59.7 | 0.724 | 0.135 | 0.141 | 0.0375 | 5.86 | 5.07 |
| 13 | 59.9 | 0.727 | 0.133 | 0.140 | 0.0351 | 5.98 | 5.17 |
| 14 | 61.9 | 0.747 | 0.121 | 0.132 | 0.0337 | 6.08 | 5.26 |
| 15 | 61.9 | 0.711 | 0.109 | 0.180 | 0.0341 | 5.97 | 5.54 |
| 16 | 64.1 | 0.781 | 0.0704 | 0.149 | 0.0619 | 6.33 | 5.76 |
| 17 | 60.3 | 0.743 | 0.0564 | 0.200 | 0.0355 | 6.68 | 5.82 |
| 18 | 60.9 | 0.751 | 0.0493 | 0.200 | 0.0341 | 6.58 | 6.11 |
| 19 | 62.0 | 0.761 | 0.0351 | 0.204 | 0.0405 | 6.53 | 6.24 |
| 20 | 60.8 | 0.706 | 0.0277 | 0.266 | 0.0316 | 6.70 | 6.69 |
| 21 | 62.2 | 0.705 | 0.0220 | 0.273 | 0.0276 | 6.84 | 6.89 |
| 22 | 61.8 | 0.663 | 0.0189 | 0.318 | 0.0217 | 6.89 | 7.02 |
| 23 | 61.3 | 0.667 | 0.0180 | 0.315 | 0.0165 | 7.07 | 7.05 |
| 24 | 61.1 | 0.578 | 0.0135 | 0.408 | 0.0199 | 6.85 | 7.14 |
| 25 | 64.0 | 0.577 | 0.0121 | 0.411 | 0.0268 | 6.92 | 7.25 |
| 26 | 65.2 | 0.423 | 0.00967 | 0.567 | 0.0467 | 6.45 | 7.30 |
| 27 | 69.0 | 0.437 | 0.00406 | 0.559 | 0.119 | 4.82 | 7.07 |

## h. Anomalies

- none flagged
