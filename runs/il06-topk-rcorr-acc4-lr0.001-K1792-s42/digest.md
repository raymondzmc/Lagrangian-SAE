# Digest: il06-topk-rcorr-acc4-lr0.001-K1792-s42

## a. Header

- run: il06-topk-rcorr-acc4-lr0.001-K1792-s42
- parent: il06-topk-rcorr-acc4-lr0.0003-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 1250 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the correction's rate is 1e-3 in place of 3e-4, at 32 contexts an update
- config diff from the parent:
  - optim.lr: 0.0003 -> 0.001

## b. Hypothesis and predictions

**Hypothesis**

B3's one further run. At 32 contexts an update the best of the three rates was the highest (0.4489 at 3e-4), so the grid is extended by one value on that side before the level is settled. 8 contexts an update is at 0.4345.

**Predictions**

- worse than 3e-4: at 8 contexts an update 3e-4 was already 7.7% worse than 1e-4
- if it is more than 4.3% below 0.4345 (under 0.416), the larger batch is the better level and B4 is run again at it; otherwise 8 contexts an update stands

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 64 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.88% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.515 against train_kl_window_mean 0.537 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.525 | 0.435 [+20.8%] | 0.989 [-47.0%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.512 | 0.429 [+19.5%] | 0.961 [-46.7%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.512 | 0.429 [+19.5%] | 0.957 [-46.5%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 1250 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 490: output_share_from_bypass at 90% of its final value
- step 600: re-mixing matrix at 90% of its final change
- step 700: bypass matrix at 90% of its final norm
- step 1200: best validation_kl on the probe batch: 0.512 nats
- step 1250: kept set never stops changing (final rate 0.261 per 100 steps)
- step 1250: correction never stops changing (final ratio 0.000585)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.15 | 1.54 | 1790 | 1.00 | 3.74 | 0.0307 |
| 20 | 1.49 | 1.15 | 1790 | 1.00 | 8.30 | 0.0444 |
| 30 | 1.30 | 1.38 | 1790 | 1.00 | 13.2 | 0.0637 |
| 40 | 1.16 | 1.19 | 1790 | 1.00 | 16.4 | 0.0700 |
| 70 | 1.06 | 1.06 | 1790 | 1.00 | 21.4 | 0.0775 |
| 110 | 0.874 | 0.921 | 1790 | 1.00 | 26.4 | 0.0816 |
| 180 | 0.811 | 0.845 | 1790 | 1.00 | 33.2 | 0.0910 |
| 290 | 0.779 | 0.808 | 1790 | 1.00 | 41.2 | 0.101 |
| 480 | 0.735 | 0.740 | 1790 | 1.00 | 52.8 | 0.115 |
| 750 | 0.641 | 0.669 | 1790 | 1.00 | 60.6 | 0.127 |
| 1250 | 0.512 | 0.533 | 1790 | 1.00 | 62.2 | 0.129 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.301 | 0.565 | 0.134 | 0.234 | 8.26 | 6.44 |
| 1 | 64.0 | 0.364 | 0.492 | 0.144 | 0.249 | 10.5 | 7.17 |
| 2 | 64.0 | 0.374 | 0.496 | 0.130 | 0.269 | 10.6 | 7.86 |
| 3 | 64.0 | 0.451 | 0.415 | 0.135 | 0.212 | 11.6 | 8.15 |
| 4 | 64.0 | 0.524 | 0.375 | 0.101 | 0.187 | 12.0 | 8.32 |
| 5 | 64.0 | 0.510 | 0.377 | 0.113 | 0.184 | 11.6 | 8.32 |
| 6 | 64.0 | 0.556 | 0.367 | 0.0776 | 0.156 | 12.8 | 8.54 |
| 7 | 64.0 | 0.555 | 0.345 | 0.100 | 0.131 | 12.5 | 8.57 |
| 8 | 64.0 | 0.555 | 0.341 | 0.104 | 0.113 | 12.9 | 8.49 |
| 9 | 64.0 | 0.548 | 0.317 | 0.135 | 0.117 | 11.2 | 8.61 |
| 10 | 64.0 | 0.510 | 0.300 | 0.190 | 0.104 | 11.3 | 8.99 |
| 11 | 64.0 | 0.552 | 0.317 | 0.131 | 0.0915 | 11.6 | 9.28 |
| 12 | 64.0 | 0.550 | 0.306 | 0.144 | 0.0789 | 11.5 | 9.33 |
| 13 | 64.0 | 0.547 | 0.309 | 0.144 | 0.0874 | 11.6 | 9.52 |
| 14 | 64.0 | 0.567 | 0.293 | 0.140 | 0.0936 | 11.6 | 9.56 |
| 15 | 64.0 | 0.537 | 0.273 | 0.190 | 0.113 | 11.3 | 10.1 |
| 16 | 64.0 | 0.588 | 0.231 | 0.180 | 0.109 | 10.9 | 10.5 |
| 17 | 64.0 | 0.660 | 0.179 | 0.161 | 0.0881 | 12.1 | 10.8 |
| 18 | 64.0 | 0.651 | 0.178 | 0.171 | 0.0762 | 11.9 | 11.6 |
| 19 | 64.0 | 0.654 | 0.153 | 0.193 | 0.0759 | 11.8 | 12.2 |
| 20 | 64.0 | 0.642 | 0.133 | 0.225 | 0.0675 | 12.4 | 12.6 |
| 21 | 64.0 | 0.631 | 0.100 | 0.269 | 0.0640 | 12.1 | 13.1 |
| 22 | 64.0 | 0.598 | 0.0935 | 0.308 | 0.0551 | 12.8 | 12.8 |
| 23 | 64.0 | 0.601 | 0.0917 | 0.307 | 0.0465 | 13.2 | 13.2 |
| 24 | 64.0 | 0.548 | 0.0778 | 0.374 | 0.0509 | 13.4 | 13.6 |
| 25 | 64.0 | 0.568 | 0.0840 | 0.348 | 0.0510 | 13.2 | 14.2 |
| 26 | 64.0 | 0.546 | 0.0747 | 0.379 | 0.0928 | 12.0 | 14.6 |
| 27 | 64.0 | 0.440 | 0.0375 | 0.523 | 0.302 | 8.58 | 13.1 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
