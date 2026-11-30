# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s1

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s1
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 17 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.04% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.554 against train_kl_window_mean 0.572 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.569 | 0.569 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.551 | 0.551 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.551 | 0.551 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1200: spike: one training batch at 2.42 nats against a mean of 0.723 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2750: spike: one training batch at 2.95 nats against a mean of 0.673 before it
- step 2850: spike: one training batch at 2.36 nats against a mean of 0.671 before it
- step 4400: best validation_kl on the probe batch: 0.540 nats
- step 5000: kept set never stops changing (final rate 0.286 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000124)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.94 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 3.17 | 3.99 | 1790 | 1.00 | 0.247 | 0.00141 |
| 20 | 2.31 | 2.82 | 1790 | 1.00 | 0.628 | 0.00329 |
| 40 | 1.35 | 1.48 | 1790 | 1.00 | 1.33 | 0.00674 |
| 60 | 0.986 | 1.14 | 1790 | 1.00 | 1.89 | 0.00791 |
| 120 | 0.850 | 0.869 | 1790 | 1.00 | 3.84 | 0.00946 |
| 220 | 0.751 | 0.849 | 1790 | 1.00 | 6.53 | 0.0113 |
| 420 | 0.696 | 0.725 | 1790 | 1.00 | 10.4 | 0.0133 |
| 800 | 0.725 | 0.730 | 1790 | 1.00 | 15.7 | 0.0162 |
| 1450 | 0.749 | 0.746 | 1790 | 1.00 | 22.7 | 0.0212 |
| 2700 | 0.674 | 0.673 | 1790 | 1.00 | 29.5 | 0.0252 |
| 5000 | 0.551 | 0.571 | 1790 | 1.00 | 31.0 | 0.0255 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.509 | 0.278 | 0.212 | 0.0806 | 3.03 | 2.96 |
| 1 | 64.0 | 0.438 | 0.258 | 0.304 | 0.0775 | 3.97 | 3.50 |
| 2 | 64.0 | 0.543 | 0.277 | 0.181 | 0.0845 | 5.06 | 4.27 |
| 3 | 64.0 | 0.516 | 0.213 | 0.272 | 0.0765 | 5.38 | 4.33 |
| 4 | 64.0 | 0.636 | 0.206 | 0.158 | 0.0675 | 5.62 | 4.25 |
| 5 | 64.0 | 0.676 | 0.197 | 0.127 | 0.0557 | 5.39 | 4.20 |
| 6 | 64.0 | 0.703 | 0.184 | 0.112 | 0.0551 | 5.66 | 4.22 |
| 7 | 64.0 | 0.696 | 0.180 | 0.124 | 0.0520 | 5.49 | 4.27 |
| 8 | 64.0 | 0.711 | 0.168 | 0.120 | 0.0419 | 5.77 | 4.29 |
| 9 | 64.0 | 0.689 | 0.144 | 0.167 | 0.0438 | 5.58 | 4.42 |
| 10 | 64.0 | 0.613 | 0.117 | 0.271 | 0.0399 | 5.48 | 4.59 |
| 11 | 64.0 | 0.709 | 0.129 | 0.162 | 0.0330 | 5.55 | 4.74 |
| 12 | 64.0 | 0.726 | 0.131 | 0.144 | 0.0320 | 5.61 | 4.84 |
| 13 | 64.0 | 0.729 | 0.127 | 0.144 | 0.0245 | 5.84 | 4.93 |
| 14 | 64.0 | 0.746 | 0.116 | 0.137 | 0.0235 | 5.87 | 5.07 |
| 15 | 64.0 | 0.712 | 0.103 | 0.184 | 0.0264 | 5.79 | 5.31 |
| 16 | 64.0 | 0.780 | 0.0666 | 0.153 | 0.0434 | 6.05 | 5.52 |
| 17 | 64.0 | 0.744 | 0.0525 | 0.204 | 0.0258 | 6.15 | 5.50 |
| 18 | 64.0 | 0.754 | 0.0449 | 0.201 | 0.0249 | 6.10 | 5.61 |
| 19 | 64.0 | 0.762 | 0.0320 | 0.206 | 0.0330 | 6.17 | 5.74 |
| 20 | 64.0 | 0.704 | 0.0262 | 0.270 | 0.0273 | 6.65 | 6.49 |
| 21 | 64.0 | 0.703 | 0.0208 | 0.277 | 0.0255 | 6.83 | 6.65 |
| 22 | 64.0 | 0.662 | 0.0183 | 0.320 | 0.0230 | 6.97 | 6.96 |
| 23 | 64.0 | 0.664 | 0.0177 | 0.319 | 0.0190 | 7.15 | 7.00 |
| 24 | 64.0 | 0.571 | 0.0132 | 0.416 | 0.0246 | 6.88 | 7.14 |
| 25 | 64.0 | 0.569 | 0.0119 | 0.419 | 0.0320 | 7.01 | 7.27 |
| 26 | 64.0 | 0.420 | 0.0100 | 0.570 | 0.0558 | 6.46 | 7.36 |
| 27 | 64.0 | 0.437 | 0.00402 | 0.559 | 0.129 | 4.84 | 7.17 |

## h. Anomalies

- none flagged
