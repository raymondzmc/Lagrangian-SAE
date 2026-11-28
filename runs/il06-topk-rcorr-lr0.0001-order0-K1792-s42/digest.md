# Digest: il06-topk-rcorr-lr0.0001-order0-K1792-s42

## a. Header

- run: il06-topk-rcorr-lr0.0001-order0-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the data order is 0 in place of 42 (the calibration batches change with it); the seed stays 42
- config diff from the parent:
  - data.order_seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B1, noise from the data order alone.

**Predictions**

- validation and test KL within 3% of the reference: the three seeds of 26 Nov, which changed seed and order together, had a standard deviation of 1.4% at 5% and 0.3% at 1%

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.439 against train_kl_window_mean 0.442 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.441 | 0.435 [+1.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.435 | 0.429 [+1.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.435 | 0.429 [+1.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 600: spike: one training batch at 1.76 nats against a mean of 0.648 before it
- step 800: spike: one training batch at 1.79 nats against a mean of 0.639 before it
- step 2150: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 3550: spike: one training batch at 1.51 nats against a mean of 0.481 before it
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.435 nats
- step 5000: kept set never stops changing (final rate 0.222 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.89 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.29 | 2.32 | 1790 | 1.00 | 0.161 | 0.00365 |
| 20 | 1.60 | 1.67 | 1790 | 1.00 | 0.416 | 0.00881 |
| 40 | 1.03 | 1.08 | 1790 | 1.00 | 0.857 | 0.0156 |
| 60 | 0.897 | 0.945 | 1790 | 1.00 | 1.23 | 0.0186 |
| 120 | 0.750 | 0.777 | 1790 | 1.00 | 2.60 | 0.0248 |
| 220 | 0.672 | 0.696 | 1790 | 1.00 | 4.32 | 0.0302 |
| 420 | 0.653 | 0.665 | 1790 | 1.00 | 7.10 | 0.0390 |
| 800 | 0.674 | 0.654 | 1790 | 1.00 | 10.3 | 0.0485 |
| 1450 | 0.557 | 0.563 | 1790 | 1.00 | 13.6 | 0.0560 |
| 2700 | 0.510 | 0.519 | 1790 | 1.00 | 17.4 | 0.0669 |
| 5000 | 0.435 | 0.438 | 1790 | 1.00 | 18.6 | 0.0705 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.443 | 0.367 | 0.190 | 0.109 | 2.67 | 2.43 |
| 1 | 64.0 | 0.417 | 0.326 | 0.258 | 0.555 | 2.95 | 2.42 |
| 2 | 64.0 | 0.447 | 0.309 | 0.244 | 0.0898 | 3.10 | 2.59 |
| 3 | 64.0 | 0.531 | 0.263 | 0.205 | 0.0751 | 3.26 | 2.70 |
| 4 | 64.0 | 0.598 | 0.255 | 0.147 | 0.0680 | 3.29 | 2.71 |
| 5 | 64.0 | 0.596 | 0.259 | 0.145 | 0.0591 | 3.25 | 2.65 |
| 6 | 64.0 | 0.646 | 0.250 | 0.104 | 0.0532 | 3.44 | 2.71 |
| 7 | 64.0 | 0.639 | 0.235 | 0.126 | 0.0408 | 3.35 | 2.73 |
| 8 | 64.0 | 0.636 | 0.235 | 0.128 | 0.0340 | 3.39 | 2.72 |
| 9 | 64.0 | 0.623 | 0.216 | 0.161 | 0.0310 | 3.24 | 2.76 |
| 10 | 64.0 | 0.570 | 0.201 | 0.229 | 0.0336 | 3.18 | 2.83 |
| 11 | 64.0 | 0.625 | 0.211 | 0.163 | 0.0291 | 3.25 | 2.87 |
| 12 | 64.0 | 0.624 | 0.204 | 0.172 | 0.0261 | 3.26 | 2.91 |
| 13 | 64.0 | 0.630 | 0.205 | 0.165 | 0.0229 | 3.29 | 3.00 |
| 14 | 64.0 | 0.641 | 0.195 | 0.165 | 0.0239 | 3.33 | 3.05 |
| 15 | 64.0 | 0.601 | 0.179 | 0.220 | 0.0294 | 3.37 | 3.21 |
| 16 | 64.0 | 0.678 | 0.143 | 0.179 | 0.0405 | 3.37 | 3.41 |
| 17 | 64.0 | 0.693 | 0.114 | 0.192 | 0.0281 | 3.70 | 3.49 |
| 18 | 64.0 | 0.688 | 0.111 | 0.201 | 0.0307 | 3.72 | 3.69 |
| 19 | 64.0 | 0.681 | 0.0887 | 0.230 | 0.0420 | 3.65 | 3.89 |
| 20 | 64.0 | 0.647 | 0.0752 | 0.278 | 0.0340 | 3.81 | 4.01 |
| 21 | 64.0 | 0.636 | 0.0563 | 0.308 | 0.0306 | 3.85 | 4.16 |
| 22 | 64.0 | 0.598 | 0.0493 | 0.353 | 0.0248 | 4.03 | 4.19 |
| 23 | 64.0 | 0.620 | 0.0475 | 0.333 | 0.0226 | 4.21 | 4.25 |
| 24 | 64.0 | 0.565 | 0.0382 | 0.397 | 0.0243 | 4.22 | 4.36 |
| 25 | 64.0 | 0.573 | 0.0401 | 0.387 | 0.0309 | 4.30 | 4.56 |
| 26 | 64.0 | 0.574 | 0.0365 | 0.390 | 0.0456 | 4.10 | 4.74 |
| 27 | 64.0 | 0.434 | 0.0147 | 0.551 | 0.0547 | 3.02 | 4.55 |

## h. Anomalies

- layer 1 alone costs 0.555 nats, 16.3 times the median layer
