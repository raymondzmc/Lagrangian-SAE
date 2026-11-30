# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s1

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s1
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 7138 against K 7168, -0.4%)
- NaN or spike: yes (0 non-finite values, 15 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.234 against train_kl_window_mean 0.240 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.238 | 0.256 [-6.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.234 | 0.244 [-4.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.234 | 0.244 [-4.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7138 | 7168 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: spike: one training batch at 1.49 nats against a mean of 0.399 before it
- step 1100: spike: one training batch at 1.52 nats against a mean of 0.412 before it
- step 1450: output_share_from_bypass at 90% of its final value
- step 1500: spike: one training batch at 1.44 nats against a mean of 0.412 before it
- step 1850: re-mixing matrix at 90% of its final change
- step 1850: bypass matrix at 90% of its final norm
- step 1900: active_count within 1% of K from here on
- step 4700: best validation_kl on the probe batch: 0.230 nats
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.170 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.736 | - | 7140 | 0.799 | 0 | 0 |
| 10 | 0.528 | 0.647 | 7530 | 0.798 | 0.145 | 0.00273 |
| 20 | 0.452 | 0.533 | 7290 | 0.803 | 0.333 | 0.00553 |
| 40 | 0.381 | 0.399 | 7300 | 0.809 | 0.743 | 0.00995 |
| 60 | 0.359 | 0.372 | 7240 | 0.810 | 1.18 | 0.0125 |
| 120 | 0.379 | 0.370 | 7160 | 0.814 | 3.03 | 0.0203 |
| 220 | 0.362 | 0.372 | 7240 | 0.817 | 4.99 | 0.0260 |
| 420 | 0.348 | 0.381 | 7190 | 0.818 | 7.45 | 0.0331 |
| 800 | 0.358 | 0.365 | 7130 | 0.823 | 10.7 | 0.0425 |
| 1450 | 0.384 | 0.412 | 7060 | 0.825 | 14.4 | 0.0526 |
| 2700 | 0.318 | 0.288 | 7170 | 0.818 | 16.8 | 0.0575 |
| 5000 | 0.234 | 0.243 | 7140 | 0.811 | 17.2 | 0.0582 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 258 | 0.483 | 0.338 | 0.179 | 0.0877 | 3.12 | 2.50 |
| 1 | 262 | 0.473 | 0.293 | 0.233 | 0.0651 | 3.34 | 2.62 |
| 2 | 260 | 0.506 | 0.274 | 0.220 | 0.0599 | 3.37 | 2.68 |
| 3 | 262 | 0.570 | 0.247 | 0.183 | 0.0598 | 3.37 | 2.77 |
| 4 | 261 | 0.622 | 0.246 | 0.132 | 0.0542 | 3.29 | 2.86 |
| 5 | 257 | 0.629 | 0.245 | 0.126 | 0.0498 | 3.32 | 2.83 |
| 6 | 255 | 0.668 | 0.239 | 0.0927 | 0.0421 | 3.47 | 2.91 |
| 7 | 251 | 0.663 | 0.224 | 0.113 | 0.0322 | 3.45 | 2.95 |
| 8 | 252 | 0.663 | 0.223 | 0.114 | 0.0263 | 3.49 | 2.94 |
| 9 | 248 | 0.654 | 0.204 | 0.142 | 0.0246 | 3.41 | 2.97 |
| 10 | 250 | 0.618 | 0.185 | 0.197 | 0.0277 | 3.29 | 2.99 |
| 11 | 251 | 0.682 | 0.181 | 0.137 | 0.0213 | 3.32 | 2.98 |
| 12 | 248 | 0.676 | 0.174 | 0.150 | 0.0208 | 3.33 | 2.99 |
| 13 | 252 | 0.685 | 0.176 | 0.139 | 0.0178 | 3.37 | 3.04 |
| 14 | 253 | 0.695 | 0.164 | 0.141 | 0.0193 | 3.33 | 3.09 |
| 15 | 254 | 0.662 | 0.148 | 0.190 | 0.0221 | 3.30 | 3.17 |
| 16 | 256 | 0.740 | 0.111 | 0.149 | 0.0264 | 3.20 | 3.26 |
| 17 | 253 | 0.731 | 0.100 | 0.169 | 0.0179 | 3.37 | 3.31 |
| 18 | 253 | 0.741 | 0.0899 | 0.169 | 0.0168 | 3.34 | 3.33 |
| 19 | 256 | 0.743 | 0.0682 | 0.189 | 0.0193 | 3.16 | 3.41 |
| 20 | 254 | 0.710 | 0.0559 | 0.234 | 0.0141 | 3.06 | 3.41 |
| 21 | 253 | 0.691 | 0.0385 | 0.271 | 0.0115 | 3.00 | 3.34 |
| 22 | 254 | 0.647 | 0.0340 | 0.319 | 0.00812 | 3.05 | 3.27 |
| 23 | 251 | 0.668 | 0.0320 | 0.300 | 0.00741 | 3.14 | 3.25 |
| 24 | 254 | 0.616 | 0.0250 | 0.359 | 0.00632 | 3.16 | 3.26 |
| 25 | 258 | 0.645 | 0.0268 | 0.329 | 0.00665 | 3.18 | 3.34 |
| 26 | 260 | 0.644 | 0.0259 | 0.330 | 0.0134 | 3.01 | 3.42 |
| 27 | 261 | 0.423 | 0.0112 | 0.565 | 0.0310 | 2.40 | 3.28 |

## h. Anomalies

- none flagged
