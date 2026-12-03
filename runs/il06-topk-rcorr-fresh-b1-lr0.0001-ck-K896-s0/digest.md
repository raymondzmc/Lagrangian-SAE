# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K896-s0

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K896-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s0
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: none: an exact repeat, run so that its trained weights are kept for the behaviour measures (the first run was collected without them)
- config diff from the parent:
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the trained correction draws no random numbers once the data order is fixed, so the repeat is the first run on another GPU.

**Predictions**

- test KL reproduces the first run's 0.5467648658902038 to every stored digit, as the 33 repeats of 30 Nov did

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.539 against train_kl_window_mean 0.550 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.549 | 0.549 [+0.0%] | - | 0.549 [+0.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.539 | 0.539 [+0.0%] | - | 0.539 [+0.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.539 | 0.539 [+0.0%] | - | 0.539 [+0.0%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 896.0 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1850: spike: one training batch at 1.90 nats against a mean of 0.702 before it
- step 2100: spike: one training batch at 1.75 nats against a mean of 0.660 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2700: spike: one training batch at 1.60 nats against a mean of 0.655 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.533 nats
- step 5000: kept set never stops changing (final rate 0.241 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.95 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.22 | 3.47 | 896 | 1.00 | 0.156 | 0.00391 |
| 20 | 2.47 | 2.70 | 896 | 1.00 | 0.423 | 0.00973 |
| 40 | 1.46 | 1.71 | 896 | 1.00 | 0.912 | 0.0185 |
| 60 | 1.25 | 1.31 | 896 | 1.00 | 1.35 | 0.0229 |
| 120 | 1.04 | 1.07 | 896 | 1.00 | 2.60 | 0.0282 |
| 220 | 0.877 | 0.901 | 896 | 1.00 | 4.21 | 0.0346 |
| 420 | 0.821 | 0.829 | 896 | 1.00 | 6.77 | 0.0434 |
| 800 | 0.743 | 0.743 | 896 | 1.00 | 9.72 | 0.0520 |
| 1450 | 0.694 | 0.724 | 896 | 1.00 | 13.6 | 0.0629 |
| 2700 | 0.624 | 0.649 | 896 | 1.00 | 17.8 | 0.0733 |
| 5000 | 0.539 | 0.533 | 896 | 1.00 | 19.3 | 0.0791 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.457 | 0.336 | 0.208 | 0.108 | 2.33 | 1.90 |
| 1 | 32.0 | 0.429 | 0.287 | 0.284 | 0.0733 | 2.38 | 1.95 |
| 2 | 32.0 | 0.447 | 0.325 | 0.227 | 0.0899 | 2.96 | 2.50 |
| 3 | 32.0 | 0.516 | 0.269 | 0.215 | 0.0806 | 3.30 | 2.67 |
| 4 | 32.0 | 0.582 | 0.264 | 0.154 | 0.0734 | 3.32 | 2.66 |
| 5 | 32.0 | 0.575 | 0.266 | 0.158 | 0.0641 | 3.31 | 2.57 |
| 6 | 32.0 | 0.629 | 0.258 | 0.113 | 0.0610 | 3.52 | 2.63 |
| 7 | 32.0 | 0.620 | 0.243 | 0.137 | 0.0453 | 3.41 | 2.66 |
| 8 | 32.0 | 0.613 | 0.247 | 0.140 | 0.0382 | 3.45 | 2.64 |
| 9 | 32.0 | 0.593 | 0.229 | 0.178 | 0.0382 | 3.23 | 2.70 |
| 10 | 32.0 | 0.535 | 0.213 | 0.252 | 0.0386 | 3.19 | 2.80 |
| 11 | 32.0 | 0.573 | 0.237 | 0.190 | 0.0348 | 3.19 | 2.84 |
| 12 | 32.0 | 0.575 | 0.234 | 0.192 | 0.0306 | 3.19 | 2.88 |
| 13 | 32.0 | 0.581 | 0.233 | 0.187 | 0.0272 | 3.23 | 2.97 |
| 14 | 32.0 | 0.588 | 0.225 | 0.187 | 0.0284 | 3.28 | 3.04 |
| 15 | 32.0 | 0.554 | 0.206 | 0.239 | 0.0350 | 3.30 | 3.22 |
| 16 | 32.0 | 0.622 | 0.166 | 0.212 | 0.0549 | 3.44 | 3.42 |
| 17 | 32.0 | 0.655 | 0.125 | 0.220 | 0.0364 | 3.86 | 3.54 |
| 18 | 32.0 | 0.641 | 0.125 | 0.234 | 0.0406 | 3.88 | 3.83 |
| 19 | 32.0 | 0.629 | 0.103 | 0.268 | 0.0564 | 3.82 | 4.12 |
| 20 | 32.0 | 0.593 | 0.0897 | 0.317 | 0.0480 | 4.22 | 4.39 |
| 21 | 32.0 | 0.581 | 0.0686 | 0.351 | 0.0457 | 4.34 | 4.63 |
| 22 | 32.0 | 0.542 | 0.0610 | 0.397 | 0.0376 | 4.53 | 4.75 |
| 23 | 32.0 | 0.566 | 0.0595 | 0.375 | 0.0397 | 4.73 | 4.85 |
| 24 | 32.0 | 0.510 | 0.0470 | 0.443 | 0.0370 | 4.66 | 5.02 |
| 25 | 32.0 | 0.513 | 0.0499 | 0.437 | 0.0455 | 4.73 | 5.27 |
| 26 | 32.0 | 0.509 | 0.0441 | 0.447 | 0.0689 | 4.52 | 5.51 |
| 27 | 32.0 | 0.399 | 0.0165 | 0.585 | 0.0864 | 3.11 | 5.33 |

## h. Anomalies

- none flagged
