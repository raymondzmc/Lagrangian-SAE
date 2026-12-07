# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s42

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K2304-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2281 against K 2304, -1.0%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.10% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.623 against train_kl_window_mean 0.692 over the last 10% of steps (-9.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.686 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.609 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.604 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2281 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 90: spike: one training batch at 5.91 nats against a mean of 1.14 before it
- step 950: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 2.93 nats against a mean of 0.949 before it
- step 1750: spike: one training batch at 3.05 nats against a mean of 1.00 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.604 nats
- step 5000: kept set never stops changing (final rate 0.318 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.04 | - | 2030 | 0.504 | 0 | 0 |
| 10 | 5.42 | 5.39 | 3520 | 0.554 | 0.178 | 0.00390 |
| 20 | 3.10 | 4.25 | 3000 | 0.601 | 0.503 | 0.00905 |
| 40 | 1.16 | 1.47 | 2590 | 0.695 | 1.18 | 0.0147 |
| 60 | 1.09 | 1.24 | 2340 | 0.703 | 1.82 | 0.0189 |
| 120 | 1.11 | 1.11 | 2290 | 0.706 | 4.45 | 0.0301 |
| 220 | 0.893 | 1.05 | 2220 | 0.704 | 6.82 | 0.0328 |
| 420 | 0.837 | 1.01 | 2340 | 0.694 | 10.2 | 0.0379 |
| 800 | 0.883 | 0.948 | 2300 | 0.688 | 14.9 | 0.0442 |
| 1450 | 0.943 | 1.02 | 2370 | 0.692 | 20.7 | 0.0552 |
| 2700 | 0.737 | 0.839 | 2250 | 0.674 | 24.9 | 0.0558 |
| 5000 | 0.604 | 0.683 | 2280 | 0.656 | 26.1 | 0.0558 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 59.9 | 0.320 | 0.410 | 0.271 | 0.153 | 4.14 | 4.15 |
| 1 | 71.4 | 0.319 | 0.470 | 0.212 | 0.0403 | 4.24 | 3.37 |
| 2 | 71.2 | 0.429 | 0.417 | 0.153 | 0.0303 | 4.05 | 3.14 |
| 3 | 72.9 | 0.518 | 0.326 | 0.156 | 0.0220 | 4.29 | 3.26 |
| 4 | 72.2 | 0.430 | 0.249 | 0.321 | 0.0329 | 4.25 | 3.41 |
| 5 | 68.3 | 0.504 | 0.210 | 0.287 | 0.0342 | 4.33 | 3.46 |
| 6 | 64.3 | 0.583 | 0.184 | 0.232 | 0.0437 | 4.10 | 3.50 |
| 7 | 63.2 | 0.614 | 0.230 | 0.156 | 0.0258 | 4.15 | 3.55 |
| 8 | 61.4 | 0.657 | 0.210 | 0.133 | 0.0367 | 4.11 | 3.56 |
| 9 | 61.1 | 0.638 | 0.211 | 0.151 | 0.0325 | 4.02 | 3.55 |
| 10 | 61.8 | 0.627 | 0.208 | 0.165 | 0.0357 | 4.18 | 3.53 |
| 11 | 61.5 | 0.618 | 0.214 | 0.169 | 0.0349 | 4.18 | 3.55 |
| 12 | 61.4 | 0.620 | 0.202 | 0.178 | 0.0373 | 4.23 | 3.56 |
| 13 | 60.0 | 0.632 | 0.217 | 0.151 | 0.0337 | 4.26 | 3.55 |
| 14 | 61.3 | 0.631 | 0.221 | 0.149 | 0.0344 | 4.29 | 3.55 |
| 15 | 60.3 | 0.653 | 0.225 | 0.121 | 0.0324 | 4.30 | 3.55 |
| 16 | 61.2 | 0.605 | 0.201 | 0.194 | 0.0269 | 4.21 | 3.54 |
| 17 | 60.9 | 0.627 | 0.226 | 0.147 | 0.0280 | 4.20 | 3.60 |
| 18 | 62.6 | 0.671 | 0.217 | 0.112 | 0.0282 | 4.10 | 3.63 |
| 19 | 62.5 | 0.636 | 0.179 | 0.185 | 0.0263 | 4.15 | 3.66 |
| 20 | 61.1 | 0.692 | 0.182 | 0.127 | 0.0256 | 4.41 | 3.70 |
| 21 | 61.8 | 0.744 | 0.170 | 0.0862 | 0.0291 | 4.43 | 3.75 |
| 22 | 60.2 | 0.740 | 0.129 | 0.131 | 0.0366 | 4.50 | 3.87 |
| 23 | 60.0 | 0.718 | 0.0989 | 0.183 | 0.0362 | 4.56 | 3.96 |
| 24 | 59.6 | 0.685 | 0.0779 | 0.238 | 0.0284 | 4.58 | 4.04 |
| 25 | 61.5 | 0.738 | 0.0745 | 0.188 | 0.0274 | 4.67 | 4.13 |
| 26 | 62.6 | 0.716 | 0.0667 | 0.217 | 0.0261 | 4.73 | 4.20 |
| 27 | 62.9 | 0.726 | 0.0620 | 0.212 | 0.0285 | 4.75 | 4.28 |
| 28 | 63.0 | 0.707 | 0.0513 | 0.241 | 0.0295 | 4.73 | 4.36 |
| 29 | 63.2 | 0.668 | 0.0433 | 0.289 | 0.0231 | 4.73 | 4.39 |
| 30 | 61.2 | 0.621 | 0.0369 | 0.343 | 0.0255 | 4.70 | 4.44 |
| 31 | 62.2 | 0.625 | 0.0333 | 0.342 | 0.0333 | 4.65 | 4.47 |
| 32 | 65.0 | 0.663 | 0.0340 | 0.303 | 0.0305 | 4.77 | 4.63 |
| 33 | 62.8 | 0.592 | 0.0276 | 0.380 | 0.0285 | 4.55 | 4.68 |
| 34 | 66.1 | 0.333 | 0.0158 | 0.651 | 0.0569 | 4.35 | 4.67 |
| 35 | 69.0 | 0.593 | 0.00633 | 0.400 | 0.100 | 3.05 | 4.51 |

## h. Anomalies

- the probe took 2690 of 25200 seconds, over the 10% allowed
