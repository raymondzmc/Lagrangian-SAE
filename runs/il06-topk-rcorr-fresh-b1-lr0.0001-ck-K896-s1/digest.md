# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K896-s1

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K896-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s1
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: none: an exact repeat, run so that its trained weights are kept for the behaviour measures (the first run was collected without them)
- config diff from the parent:
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the trained correction draws no random numbers once the data order is fixed, so the repeat is the first run on another GPU.

**Predictions**

- test KL reproduces the first run's 0.5483377446193322 to every stored digit, as the 33 repeats of 30 Nov did

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.24% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.559 against train_kl_window_mean 0.555 over the last 10% of steps (+0.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.552 | 0.552 [+0.0%] | - | 0.552 [+0.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.549 | 0.549 [+0.0%] | - | 0.549 [+0.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.549 | 0.549 [+0.0%] | - | 0.549 [+0.0%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 896.0 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1650: spike: one training batch at 1.61 nats against a mean of 0.714 before it
- step 2300: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 3250: spike: one training batch at 1.21 nats against a mean of 0.602 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.549 nats
- step 5000: kept set never stops changing (final rate 0.246 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.99 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.08 | 3.53 | 896 | 1.00 | 0.153 | 0.00381 |
| 20 | 2.40 | 2.69 | 896 | 1.00 | 0.416 | 0.00976 |
| 40 | 1.44 | 1.53 | 896 | 1.00 | 0.899 | 0.0184 |
| 60 | 1.21 | 1.26 | 896 | 1.00 | 1.27 | 0.0218 |
| 120 | 1.04 | 1.05 | 896 | 1.00 | 2.52 | 0.0284 |
| 220 | 0.910 | 0.931 | 896 | 1.00 | 4.09 | 0.0340 |
| 420 | 0.831 | 0.885 | 896 | 1.00 | 6.56 | 0.0421 |
| 800 | 0.766 | 0.760 | 896 | 1.00 | 9.66 | 0.0514 |
| 1450 | 0.743 | 0.805 | 896 | 1.00 | 13.7 | 0.0629 |
| 2700 | 0.641 | 0.603 | 896 | 1.00 | 17.6 | 0.0738 |
| 5000 | 0.549 | 0.558 | 896 | 1.00 | 19.2 | 0.0795 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.440 | 0.358 | 0.202 | 0.108 | 2.54 | 2.17 |
| 1 | 32.0 | 0.417 | 0.310 | 0.273 | 0.183 | 2.70 | 2.13 |
| 2 | 32.0 | 0.426 | 0.319 | 0.255 | 0.0896 | 2.84 | 2.40 |
| 3 | 32.0 | 0.516 | 0.269 | 0.215 | 0.0832 | 3.20 | 2.57 |
| 4 | 32.0 | 0.583 | 0.264 | 0.153 | 0.0722 | 3.32 | 2.55 |
| 5 | 32.0 | 0.576 | 0.268 | 0.156 | 0.0657 | 3.28 | 2.46 |
| 6 | 32.0 | 0.631 | 0.257 | 0.112 | 0.0629 | 3.44 | 2.51 |
| 7 | 32.0 | 0.621 | 0.242 | 0.136 | 0.0445 | 3.36 | 2.54 |
| 8 | 32.0 | 0.619 | 0.243 | 0.138 | 0.0387 | 3.40 | 2.53 |
| 9 | 32.0 | 0.597 | 0.227 | 0.176 | 0.0379 | 3.13 | 2.60 |
| 10 | 32.0 | 0.534 | 0.213 | 0.253 | 0.0379 | 3.10 | 2.69 |
| 11 | 32.0 | 0.578 | 0.235 | 0.187 | 0.0344 | 3.13 | 2.73 |
| 12 | 32.0 | 0.577 | 0.229 | 0.194 | 0.0300 | 3.18 | 2.78 |
| 13 | 32.0 | 0.583 | 0.230 | 0.187 | 0.0270 | 3.24 | 2.88 |
| 14 | 32.0 | 0.589 | 0.223 | 0.188 | 0.0283 | 3.26 | 2.94 |
| 15 | 32.0 | 0.554 | 0.205 | 0.241 | 0.0350 | 3.31 | 3.13 |
| 16 | 32.0 | 0.624 | 0.166 | 0.211 | 0.0545 | 3.40 | 3.31 |
| 17 | 32.0 | 0.661 | 0.123 | 0.216 | 0.0355 | 3.84 | 3.44 |
| 18 | 32.0 | 0.645 | 0.124 | 0.230 | 0.0392 | 3.88 | 3.79 |
| 19 | 32.0 | 0.631 | 0.103 | 0.266 | 0.0569 | 3.75 | 4.04 |
| 20 | 32.0 | 0.593 | 0.0890 | 0.318 | 0.0483 | 4.16 | 4.31 |
| 21 | 32.0 | 0.580 | 0.0687 | 0.351 | 0.0461 | 4.29 | 4.59 |
| 22 | 32.0 | 0.542 | 0.0602 | 0.398 | 0.0375 | 4.50 | 4.70 |
| 23 | 32.0 | 0.571 | 0.0598 | 0.369 | 0.0393 | 4.72 | 4.83 |
| 24 | 32.0 | 0.513 | 0.0469 | 0.440 | 0.0366 | 4.65 | 5.01 |
| 25 | 32.0 | 0.515 | 0.0491 | 0.436 | 0.0452 | 4.71 | 5.27 |
| 26 | 32.0 | 0.509 | 0.0440 | 0.447 | 0.0694 | 4.51 | 5.52 |
| 27 | 32.0 | 0.391 | 0.0167 | 0.593 | 0.0858 | 3.13 | 5.33 |

## h. Anomalies

- none flagged
