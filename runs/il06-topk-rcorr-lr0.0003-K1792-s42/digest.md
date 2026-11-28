# Digest: il06-topk-rcorr-lr0.0003-K1792-s42

## a. Header

- run: il06-topk-rcorr-lr0.0003-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the correction's rate is 0.0003 in place of 1e-4
- config diff from the parent:
  - optim.lr: 0.0001 -> 0.0003

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B3: the three-value grid at 8 contexts an update.

**Predictions**

- worse than 1e-4: at 5% a rate of 1e-3 was 77% worse
- if this rate is the best of the three, the grid is extended by one value on its side before a level is chosen

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.79% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.470 against train_kl_window_mean 0.478 over the last 10% of steps (-1.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.468 | 0.435 [+7.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.466 | 0.429 [+8.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.466 | 0.429 [+8.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 270: spike: one training batch at 2.01 nats against a mean of 0.816 before it
- step 350: spike: one training batch at 1.88 nats against a mean of 0.848 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 2350: spike: one training batch at 1.51 nats against a mean of 0.669 before it
- step 4900: best validation_kl on the probe batch: 0.463 nats
- step 5000: kept set never stops changing (final rate 0.233 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000262)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.74 | 2.08 | 1790 | 1.00 | 0.400 | 0.00785 |
| 20 | 1.17 | 1.36 | 1790 | 1.00 | 0.977 | 0.0168 |
| 40 | 0.872 | 0.953 | 1790 | 1.00 | 1.91 | 0.0231 |
| 60 | 0.844 | 0.907 | 1790 | 1.00 | 2.86 | 0.0268 |
| 120 | 0.901 | 0.855 | 1790 | 1.00 | 8.18 | 0.0421 |
| 220 | 0.817 | 0.789 | 1790 | 1.00 | 11.9 | 0.0502 |
| 420 | 0.813 | 0.760 | 1790 | 1.00 | 18.2 | 0.0654 |
| 800 | 0.768 | 0.736 | 1790 | 1.00 | 25.1 | 0.0786 |
| 1450 | 0.725 | 0.678 | 1790 | 1.00 | 33.9 | 0.0948 |
| 2700 | 0.591 | 0.605 | 1790 | 1.00 | 42.4 | 0.108 |
| 5000 | 0.466 | 0.483 | 1790 | 1.00 | 44.7 | 0.113 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.351 | 0.502 | 0.147 | 0.166 | 6.26 | 4.73 |
| 1 | 64.0 | 0.384 | 0.443 | 0.173 | 0.149 | 7.56 | 5.28 |
| 2 | 64.0 | 0.416 | 0.443 | 0.141 | 0.141 | 8.30 | 5.59 |
| 3 | 64.0 | 0.492 | 0.367 | 0.141 | 0.122 | 8.44 | 5.71 |
| 4 | 64.0 | 0.557 | 0.336 | 0.106 | 0.121 | 8.29 | 5.75 |
| 5 | 64.0 | 0.537 | 0.350 | 0.113 | 0.107 | 8.37 | 5.70 |
| 6 | 64.0 | 0.581 | 0.340 | 0.0789 | 0.0968 | 8.83 | 5.78 |
| 7 | 64.0 | 0.579 | 0.320 | 0.100 | 0.0756 | 8.83 | 5.80 |
| 8 | 64.0 | 0.578 | 0.318 | 0.104 | 0.0631 | 8.75 | 5.74 |
| 9 | 64.0 | 0.570 | 0.304 | 0.126 | 0.0566 | 7.65 | 5.88 |
| 10 | 64.0 | 0.529 | 0.288 | 0.183 | 0.0614 | 8.09 | 6.11 |
| 11 | 64.0 | 0.568 | 0.303 | 0.129 | 0.0545 | 8.32 | 6.27 |
| 12 | 64.0 | 0.567 | 0.293 | 0.140 | 0.0423 | 8.43 | 6.34 |
| 13 | 64.0 | 0.571 | 0.294 | 0.135 | 0.0415 | 8.51 | 6.53 |
| 14 | 64.0 | 0.587 | 0.279 | 0.135 | 0.0450 | 8.46 | 6.66 |
| 15 | 64.0 | 0.558 | 0.258 | 0.184 | 0.0571 | 8.38 | 7.00 |
| 16 | 64.0 | 0.622 | 0.215 | 0.164 | 0.0602 | 7.82 | 7.44 |
| 17 | 64.0 | 0.678 | 0.167 | 0.155 | 0.0532 | 8.65 | 7.65 |
| 18 | 64.0 | 0.671 | 0.162 | 0.167 | 0.0498 | 8.37 | 8.12 |
| 19 | 64.0 | 0.672 | 0.136 | 0.191 | 0.0587 | 8.40 | 8.56 |
| 20 | 64.0 | 0.656 | 0.117 | 0.227 | 0.0498 | 8.61 | 8.82 |
| 21 | 64.0 | 0.646 | 0.0881 | 0.266 | 0.0452 | 8.68 | 9.09 |
| 22 | 64.0 | 0.608 | 0.0810 | 0.311 | 0.0399 | 9.05 | 9.07 |
| 23 | 64.0 | 0.618 | 0.0780 | 0.305 | 0.0358 | 9.42 | 9.21 |
| 24 | 64.0 | 0.563 | 0.0661 | 0.371 | 0.0386 | 9.46 | 9.55 |
| 25 | 64.0 | 0.573 | 0.0728 | 0.354 | 0.0422 | 9.61 | 10.1 |
| 26 | 64.0 | 0.550 | 0.0669 | 0.383 | 0.0760 | 9.05 | 10.7 |
| 27 | 64.0 | 0.401 | 0.0353 | 0.564 | 0.267 | 7.36 | 10.4 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
