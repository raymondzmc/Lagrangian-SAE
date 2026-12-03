# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K7168-s1

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K7168-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s1
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: none: an exact repeat, run so that its trained weights are kept for the behaviour measures (the first run was collected without them)
- config diff from the parent:
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

Top-k with the trained correction draws no random numbers once the data order is fixed, so the repeat is the first run on another GPU.

**Predictions**

- test KL reproduces the first run's 0.25372850234087774 to every stored digit, as the 33 repeats of 30 Nov did

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.248 against train_kl_window_mean 0.257 over the last 10% of steps (-3.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.256 | 0.256 [+0.0%] | - | 0.256 [+0.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.244 | 0.244 [+0.0%] | - | 0.244 [+0.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.244 | 0.244 [+0.0%] | - | 0.244 [+0.0%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7168 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 550: spike: one training batch at 1.86 nats against a mean of 0.422 before it
- step 1300: spike: one training batch at 1.32 nats against a mean of 0.404 before it
- step 1450: output_share_from_bypass at 90% of its final value
- step 1650: spike: one training batch at 1.23 nats against a mean of 0.384 before it
- step 1850: re-mixing matrix at 90% of its final change
- step 1850: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.244 nats
- step 5000: kept set never stops changing (final rate 0.178 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.769 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.604 | 0.700 | 7170 | 1.00 | 0.141 | 0.00264 |
| 20 | 0.524 | 0.582 | 7170 | 1.00 | 0.330 | 0.00548 |
| 40 | 0.430 | 0.445 | 7170 | 1.00 | 0.737 | 0.00993 |
| 60 | 0.400 | 0.411 | 7170 | 1.00 | 1.17 | 0.0125 |
| 120 | 0.416 | 0.411 | 7170 | 1.00 | 2.99 | 0.0201 |
| 220 | 0.384 | 0.413 | 7170 | 1.00 | 4.96 | 0.0259 |
| 420 | 0.408 | 0.441 | 7170 | 1.00 | 7.71 | 0.0345 |
| 800 | 0.415 | 0.431 | 7170 | 1.00 | 11.3 | 0.0447 |
| 1450 | 0.386 | 0.433 | 7170 | 1.00 | 14.7 | 0.0530 |
| 2700 | 0.314 | 0.302 | 7170 | 1.00 | 17.0 | 0.0576 |
| 5000 | 0.244 | 0.260 | 7170 | 1.00 | 17.5 | 0.0585 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.463 | 0.363 | 0.173 | 0.0986 | 3.62 | 2.80 |
| 1 | 256 | 0.468 | 0.302 | 0.230 | 0.0684 | 3.41 | 2.65 |
| 2 | 256 | 0.506 | 0.273 | 0.221 | 0.0685 | 3.38 | 2.68 |
| 3 | 256 | 0.570 | 0.248 | 0.182 | 0.0641 | 3.40 | 2.80 |
| 4 | 256 | 0.620 | 0.248 | 0.133 | 0.0556 | 3.32 | 2.88 |
| 5 | 256 | 0.628 | 0.247 | 0.125 | 0.0504 | 3.35 | 2.87 |
| 6 | 256 | 0.672 | 0.236 | 0.0927 | 0.0403 | 3.51 | 2.95 |
| 7 | 256 | 0.663 | 0.223 | 0.114 | 0.0313 | 3.48 | 2.98 |
| 8 | 256 | 0.665 | 0.221 | 0.114 | 0.0264 | 3.51 | 2.98 |
| 9 | 256 | 0.656 | 0.203 | 0.141 | 0.0232 | 3.40 | 2.99 |
| 10 | 256 | 0.619 | 0.184 | 0.197 | 0.0271 | 3.30 | 3.00 |
| 11 | 256 | 0.683 | 0.179 | 0.138 | 0.0189 | 3.34 | 2.99 |
| 12 | 256 | 0.675 | 0.175 | 0.151 | 0.0180 | 3.35 | 3.00 |
| 13 | 256 | 0.682 | 0.177 | 0.140 | 0.0153 | 3.38 | 3.04 |
| 14 | 256 | 0.693 | 0.165 | 0.142 | 0.0169 | 3.34 | 3.08 |
| 15 | 256 | 0.663 | 0.148 | 0.189 | 0.0200 | 3.32 | 3.15 |
| 16 | 256 | 0.740 | 0.111 | 0.149 | 0.0215 | 3.15 | 3.23 |
| 17 | 256 | 0.733 | 0.0987 | 0.168 | 0.0157 | 3.28 | 3.27 |
| 18 | 256 | 0.742 | 0.0885 | 0.169 | 0.0135 | 3.28 | 3.29 |
| 19 | 256 | 0.743 | 0.0664 | 0.190 | 0.0163 | 3.17 | 3.36 |
| 20 | 256 | 0.711 | 0.0553 | 0.234 | 0.0123 | 3.12 | 3.39 |
| 21 | 256 | 0.691 | 0.0382 | 0.271 | 0.0109 | 3.07 | 3.36 |
| 22 | 256 | 0.648 | 0.0339 | 0.319 | 0.00819 | 3.19 | 3.30 |
| 23 | 256 | 0.669 | 0.0319 | 0.299 | 0.00854 | 3.29 | 3.30 |
| 24 | 256 | 0.615 | 0.0253 | 0.359 | 0.00826 | 3.32 | 3.32 |
| 25 | 256 | 0.644 | 0.0266 | 0.329 | 0.00974 | 3.35 | 3.42 |
| 26 | 256 | 0.642 | 0.0260 | 0.332 | 0.0162 | 3.18 | 3.50 |
| 27 | 256 | 0.423 | 0.0112 | 0.566 | 0.0328 | 2.51 | 3.33 |

## h. Anomalies

- none flagged
