# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K9216-s42

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K9216-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 9167 against K 9216, -0.5%)
- NaN or spike: yes (0 non-finite values, 29 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.16% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.403 against train_kl_window_mean 0.454 over the last 10% of steps (-11.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.446 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.394 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.391 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9167 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 2.53 nats against a mean of 0.689 before it
- step 950: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 2150: spike: one training batch at 2.27 nats against a mean of 0.625 before it
- step 2450: spike: one training batch at 2.39 nats against a mean of 0.571 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4650: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.391 nats
- step 5000: kept set never stops changing (final rate 0.267 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.80 | - | 7800 | 0.643 | 0 | 0 |
| 10 | 1.77 | 3.20 | 13400 | 0.600 | 0.201 | 0.00342 |
| 20 | 0.894 | 1.25 | 10700 | 0.682 | 0.513 | 0.00714 |
| 40 | 0.614 | 0.769 | 9820 | 0.720 | 1.01 | 0.0102 |
| 60 | 0.572 | 0.650 | 9300 | 0.722 | 1.48 | 0.0125 |
| 120 | 0.510 | 0.601 | 9320 | 0.711 | 3.40 | 0.0171 |
| 220 | 0.604 | 0.732 | 9170 | 0.728 | 6.77 | 0.0272 |
| 420 | 0.512 | 0.576 | 9180 | 0.714 | 9.73 | 0.0275 |
| 800 | 0.612 | 0.689 | 9200 | 0.725 | 14.7 | 0.0356 |
| 1450 | 0.590 | 0.623 | 9360 | 0.711 | 20.0 | 0.0404 |
| 2700 | 0.524 | 0.600 | 9070 | 0.701 | 24.5 | 0.0447 |
| 5000 | 0.391 | 0.450 | 9170 | 0.680 | 25.5 | 0.0431 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 242 | 0.388 | 0.326 | 0.286 | 0.0521 | 3.07 | 3.26 |
| 1 | 289 | 0.404 | 0.341 | 0.254 | 0.0276 | 4.05 | 2.91 |
| 2 | 280 | 0.507 | 0.322 | 0.171 | 0.0206 | 3.85 | 3.09 |
| 3 | 288 | 0.567 | 0.266 | 0.167 | 0.0202 | 4.20 | 3.11 |
| 4 | 296 | 0.478 | 0.194 | 0.328 | 0.0177 | 4.22 | 3.25 |
| 5 | 281 | 0.527 | 0.169 | 0.304 | 0.0217 | 4.22 | 3.43 |
| 6 | 266 | 0.566 | 0.170 | 0.265 | 0.0279 | 4.09 | 3.50 |
| 7 | 265 | 0.639 | 0.197 | 0.164 | 0.0209 | 4.10 | 3.55 |
| 8 | 249 | 0.676 | 0.186 | 0.139 | 0.0278 | 4.02 | 3.54 |
| 9 | 253 | 0.660 | 0.188 | 0.153 | 0.0255 | 3.86 | 3.53 |
| 10 | 248 | 0.645 | 0.188 | 0.167 | 0.0291 | 3.95 | 3.52 |
| 11 | 244 | 0.636 | 0.191 | 0.173 | 0.0279 | 3.95 | 3.52 |
| 12 | 244 | 0.640 | 0.181 | 0.179 | 0.0279 | 4.03 | 3.53 |
| 13 | 242 | 0.659 | 0.194 | 0.146 | 0.0248 | 3.98 | 3.56 |
| 14 | 245 | 0.658 | 0.198 | 0.144 | 0.0281 | 4.04 | 3.56 |
| 15 | 242 | 0.686 | 0.199 | 0.115 | 0.0240 | 4.10 | 3.57 |
| 16 | 244 | 0.622 | 0.184 | 0.195 | 0.0214 | 4.07 | 3.65 |
| 17 | 243 | 0.664 | 0.193 | 0.144 | 0.0200 | 4.20 | 3.71 |
| 18 | 248 | 0.709 | 0.186 | 0.104 | 0.0198 | 4.12 | 3.74 |
| 19 | 247 | 0.677 | 0.150 | 0.172 | 0.0185 | 4.23 | 3.80 |
| 20 | 246 | 0.725 | 0.156 | 0.119 | 0.0174 | 4.38 | 3.83 |
| 21 | 250 | 0.774 | 0.147 | 0.0789 | 0.0207 | 4.46 | 3.90 |
| 22 | 247 | 0.763 | 0.115 | 0.122 | 0.0248 | 4.47 | 4.05 |
| 23 | 243 | 0.739 | 0.0873 | 0.173 | 0.0227 | 4.55 | 4.11 |
| 24 | 240 | 0.709 | 0.0677 | 0.223 | 0.0182 | 4.53 | 4.15 |
| 25 | 243 | 0.763 | 0.0631 | 0.174 | 0.0168 | 4.59 | 4.20 |
| 26 | 249 | 0.745 | 0.0549 | 0.200 | 0.0136 | 4.62 | 4.23 |
| 27 | 253 | 0.760 | 0.0490 | 0.191 | 0.0130 | 4.65 | 4.26 |
| 28 | 251 | 0.748 | 0.0382 | 0.213 | 0.0151 | 4.64 | 4.29 |
| 29 | 254 | 0.710 | 0.0314 | 0.258 | 0.0124 | 4.64 | 4.31 |
| 30 | 250 | 0.673 | 0.0260 | 0.301 | 0.0118 | 4.68 | 4.34 |
| 31 | 249 | 0.682 | 0.0223 | 0.295 | 0.0175 | 4.66 | 4.37 |
| 32 | 250 | 0.717 | 0.0223 | 0.261 | 0.0130 | 4.72 | 4.42 |
| 33 | 247 | 0.658 | 0.0181 | 0.324 | 0.0140 | 4.61 | 4.44 |
| 34 | 261 | 0.406 | 0.0118 | 0.582 | 0.0297 | 4.39 | 4.38 |
| 35 | 274 | 0.637 | 0.00509 | 0.358 | 0.0264 | 3.23 | 4.19 |

## h. Anomalies

- the probe took 2690 of 25200 seconds, over the 10% allowed
