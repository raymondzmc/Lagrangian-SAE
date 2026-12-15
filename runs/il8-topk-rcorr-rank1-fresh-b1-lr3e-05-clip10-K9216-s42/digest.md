# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K9216-s42

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K9216-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- within 2% of this model's top-k + trained correction on the three-seed mean, as on Qwen3-0.6B (within 0.6% there)

## c. Health flags

- reached the count: yes (active_count 9216 against K 9216, +0.0%)
- NaN or spike: yes (0 non-finite values, 21 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.57% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.450 against train_kl_window_mean 0.499 over the last 10% of steps (-9.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.491 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.448 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.448 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9216 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 2.58 nats against a mean of 0.726 before it
- step 1150: output_share_from_bypass at 90% of its final value
- step 1350: spike: one training batch at 2.19 nats against a mean of 0.716 before it
- step 2000: bypass matrix at 90% of its final norm
- step 2050: re-mixing matrix at 90% of its final change
- step 2550: spike: one training batch at 2.57 nats against a mean of 0.624 before it
- step 4950: best validation_kl on the probe batch: 0.444 nats
- step 5000: kept set never stops changing (final rate 0.274 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.05 | - | 9220 | 1.00 | 0 | 0 |
| 10 | 1.65 | 3.00 | 9220 | 1.00 | 0.212 | 0.00361 |
| 20 | 0.866 | 1.22 | 9220 | 1.00 | 0.530 | 0.00765 |
| 40 | 0.610 | 0.789 | 9220 | 1.00 | 1.31 | 0.0126 |
| 60 | 0.652 | 0.726 | 9220 | 1.00 | 2.19 | 0.0158 |
| 120 | 0.632 | 0.745 | 9220 | 1.00 | 5.18 | 0.0236 |
| 220 | 0.639 | 0.794 | 9220 | 1.00 | 8.53 | 0.0293 |
| 420 | 0.635 | 0.759 | 9220 | 1.00 | 12.4 | 0.0339 |
| 800 | 0.662 | 0.758 | 9220 | 1.00 | 17.2 | 0.0402 |
| 1450 | 0.666 | 0.707 | 9220 | 1.00 | 22.3 | 0.0457 |
| 2700 | 0.645 | 0.622 | 9220 | 1.00 | 26.7 | 0.0494 |
| 5000 | 0.448 | 0.494 | 9220 | 1.00 | 27.7 | 0.0487 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.323 | 0.429 | 0.248 | 0.123 | 4.31 | 4.25 |
| 1 | 256 | 0.348 | 0.426 | 0.226 | 0.0309 | 4.42 | 3.66 |
| 2 | 256 | 0.492 | 0.349 | 0.159 | 0.0308 | 4.25 | 3.63 |
| 3 | 256 | 0.542 | 0.305 | 0.153 | 0.0322 | 4.51 | 3.70 |
| 4 | 256 | 0.448 | 0.246 | 0.305 | 0.0326 | 4.65 | 3.83 |
| 5 | 256 | 0.513 | 0.207 | 0.280 | 0.0272 | 4.62 | 3.93 |
| 6 | 256 | 0.560 | 0.199 | 0.241 | 0.0325 | 4.52 | 3.97 |
| 7 | 256 | 0.624 | 0.227 | 0.148 | 0.0215 | 4.56 | 4.03 |
| 8 | 256 | 0.665 | 0.210 | 0.125 | 0.0289 | 4.55 | 4.06 |
| 9 | 256 | 0.650 | 0.210 | 0.141 | 0.0271 | 4.57 | 4.06 |
| 10 | 256 | 0.633 | 0.212 | 0.155 | 0.0296 | 4.58 | 4.05 |
| 11 | 256 | 0.627 | 0.214 | 0.159 | 0.0259 | 4.54 | 4.05 |
| 12 | 256 | 0.636 | 0.202 | 0.163 | 0.0269 | 4.56 | 4.05 |
| 13 | 256 | 0.652 | 0.212 | 0.136 | 0.0240 | 4.66 | 4.04 |
| 14 | 256 | 0.651 | 0.217 | 0.132 | 0.0294 | 4.68 | 4.05 |
| 15 | 256 | 0.675 | 0.218 | 0.107 | 0.0224 | 4.73 | 4.07 |
| 16 | 256 | 0.624 | 0.201 | 0.175 | 0.0202 | 4.74 | 4.10 |
| 17 | 256 | 0.660 | 0.213 | 0.127 | 0.0178 | 4.71 | 4.13 |
| 18 | 256 | 0.699 | 0.205 | 0.0964 | 0.0205 | 4.58 | 4.15 |
| 19 | 256 | 0.673 | 0.166 | 0.161 | 0.0147 | 4.60 | 4.18 |
| 20 | 256 | 0.720 | 0.170 | 0.110 | 0.0157 | 4.72 | 4.21 |
| 21 | 256 | 0.767 | 0.159 | 0.0745 | 0.0142 | 4.69 | 4.26 |
| 22 | 256 | 0.762 | 0.124 | 0.115 | 0.0173 | 4.67 | 4.33 |
| 23 | 256 | 0.740 | 0.0966 | 0.163 | 0.0200 | 4.70 | 4.39 |
| 24 | 256 | 0.718 | 0.0747 | 0.207 | 0.0142 | 4.69 | 4.42 |
| 25 | 256 | 0.768 | 0.0694 | 0.163 | 0.0136 | 4.75 | 4.42 |
| 26 | 256 | 0.750 | 0.0610 | 0.189 | 0.0124 | 4.78 | 4.44 |
| 27 | 256 | 0.767 | 0.0533 | 0.180 | 0.0110 | 4.79 | 4.45 |
| 28 | 256 | 0.755 | 0.0407 | 0.204 | 0.0138 | 4.79 | 4.46 |
| 29 | 256 | 0.717 | 0.0337 | 0.249 | 0.0107 | 4.80 | 4.47 |
| 30 | 256 | 0.681 | 0.0272 | 0.291 | 0.0105 | 4.84 | 4.49 |
| 31 | 256 | 0.690 | 0.0234 | 0.286 | 0.0121 | 4.85 | 4.51 |
| 32 | 256 | 0.725 | 0.0229 | 0.252 | 0.0165 | 4.88 | 4.56 |
| 33 | 256 | 0.666 | 0.0185 | 0.316 | 0.0143 | 4.79 | 4.58 |
| 34 | 256 | 0.416 | 0.0122 | 0.572 | 0.0370 | 4.58 | 4.53 |
| 35 | 256 | 0.629 | 0.00544 | 0.365 | 0.0341 | 3.50 | 4.33 |

## h. Anomalies

- layer 0 alone costs 0.123 nats, 5.73 times the median layer
- the probe took 1050 of 3700 seconds, over the 10% allowed
