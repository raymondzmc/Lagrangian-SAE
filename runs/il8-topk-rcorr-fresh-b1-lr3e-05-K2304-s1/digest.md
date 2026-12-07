# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K2304-s1

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K2304-s1
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2304 against K 2304, +0.0%)
- NaN or spike: yes (0 non-finite values, 21 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.16% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.648 against train_kl_window_mean 0.729 over the last 10% of steps (-11.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.725 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.640 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.640 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2304 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 110: spike: one training batch at 6.11 nats against a mean of 1.10 before it
- step 280: output_share_from_bypass at 90% of its final value
- step 700: spike: one training batch at 4.65 nats against a mean of 1.10 before it
- step 1050: spike: one training batch at 4.15 nats against a mean of 1.09 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4100: correction_update_to_weight_ratio under 1e-4 from here on
- step 4750: best validation_kl on the probe batch: 0.631 nats
- step 5000: kept set never stops changing (final rate 0.357 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.90 | - | 2300 | 1.00 | 0 | 0 |
| 10 | 5.44 | 5.74 | 2300 | 1.00 | 0.157 | 0.00324 |
| 20 | 3.67 | 4.46 | 2300 | 1.00 | 0.442 | 0.00863 |
| 40 | 1.43 | 1.67 | 2300 | 1.00 | 1.11 | 0.0144 |
| 60 | 1.06 | 1.29 | 2300 | 1.00 | 1.69 | 0.0189 |
| 120 | 5.75 | 5.67 | 2300 | 1.00 | 4.10 | 0.0188 |
| 220 | 4.36 | 4.59 | 2300 | 1.00 | 5.29 | 0.0384 |
| 420 | 1.14 | 1.20 | 2300 | 1.00 | 10.9 | 0.0448 |
| 800 | 1.14 | 1.11 | 2300 | 1.00 | 16.0 | 0.0481 |
| 1450 | 0.932 | 0.983 | 2300 | 1.00 | 20.4 | 0.0518 |
| 2700 | 0.757 | 0.828 | 2300 | 1.00 | 24.4 | 0.0547 |
| 5000 | 0.640 | 0.732 | 2300 | 1.00 | 25.6 | 0.0552 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.331 | 0.391 | 0.278 | 0.142 | 2.98 | 2.96 |
| 1 | 64.0 | 0.332 | 0.454 | 0.213 | 0.108 | 2.91 | 2.43 |
| 2 | 64.0 | 0.440 | 0.398 | 0.161 | 0.0916 | 2.87 | 2.44 |
| 3 | 64.0 | 0.499 | 0.346 | 0.155 | 0.0242 | 3.31 | 2.79 |
| 4 | 64.0 | 0.416 | 0.261 | 0.322 | 0.0276 | 3.88 | 3.28 |
| 5 | 64.0 | 0.488 | 0.216 | 0.296 | 0.0310 | 4.22 | 3.44 |
| 6 | 64.0 | 0.531 | 0.201 | 0.268 | 0.0542 | 4.14 | 3.49 |
| 7 | 64.0 | 0.614 | 0.228 | 0.159 | 0.0286 | 4.22 | 3.58 |
| 8 | 64.0 | 0.662 | 0.207 | 0.131 | 0.0382 | 4.16 | 3.58 |
| 9 | 64.0 | 0.643 | 0.206 | 0.151 | 0.0329 | 4.02 | 3.59 |
| 10 | 64.0 | 0.633 | 0.204 | 0.163 | 0.0365 | 4.16 | 3.57 |
| 11 | 64.0 | 0.621 | 0.210 | 0.169 | 0.0344 | 4.10 | 3.57 |
| 12 | 64.0 | 0.626 | 0.197 | 0.177 | 0.0368 | 4.29 | 3.59 |
| 13 | 64.0 | 0.636 | 0.213 | 0.151 | 0.0295 | 4.24 | 3.58 |
| 14 | 64.0 | 0.638 | 0.215 | 0.147 | 0.0316 | 4.30 | 3.58 |
| 15 | 64.0 | 0.660 | 0.219 | 0.120 | 0.0279 | 4.29 | 3.59 |
| 16 | 64.0 | 0.607 | 0.201 | 0.192 | 0.0249 | 4.10 | 3.63 |
| 17 | 64.0 | 0.631 | 0.222 | 0.147 | 0.0234 | 4.23 | 3.70 |
| 18 | 64.0 | 0.665 | 0.223 | 0.112 | 0.0228 | 4.05 | 3.72 |
| 19 | 64.0 | 0.633 | 0.184 | 0.184 | 0.0193 | 3.95 | 3.76 |
| 20 | 64.0 | 0.690 | 0.183 | 0.127 | 0.0212 | 4.42 | 3.77 |
| 21 | 64.0 | 0.740 | 0.173 | 0.0874 | 0.0224 | 4.47 | 3.82 |
| 22 | 64.0 | 0.735 | 0.132 | 0.132 | 0.0272 | 4.68 | 3.96 |
| 23 | 64.0 | 0.715 | 0.102 | 0.183 | 0.0261 | 4.67 | 4.03 |
| 24 | 64.0 | 0.680 | 0.0788 | 0.241 | 0.0219 | 4.77 | 4.07 |
| 25 | 64.0 | 0.734 | 0.0751 | 0.191 | 0.0195 | 4.89 | 4.14 |
| 26 | 64.0 | 0.712 | 0.0679 | 0.220 | 0.0177 | 4.91 | 4.22 |
| 27 | 64.0 | 0.724 | 0.0617 | 0.214 | 0.0191 | 4.92 | 4.29 |
| 28 | 64.0 | 0.708 | 0.0507 | 0.241 | 0.0203 | 4.93 | 4.35 |
| 29 | 64.0 | 0.668 | 0.0421 | 0.290 | 0.0190 | 4.94 | 4.41 |
| 30 | 64.0 | 0.623 | 0.0359 | 0.341 | 0.0202 | 4.95 | 4.46 |
| 31 | 64.0 | 0.627 | 0.0325 | 0.340 | 0.0308 | 4.85 | 4.51 |
| 32 | 64.0 | 0.664 | 0.0328 | 0.303 | 0.0283 | 4.91 | 4.62 |
| 33 | 64.0 | 0.593 | 0.0264 | 0.381 | 0.0279 | 4.57 | 4.64 |
| 34 | 64.0 | 0.338 | 0.0157 | 0.647 | 0.0606 | 4.09 | 4.56 |
| 35 | 64.0 | 0.613 | 0.00616 | 0.381 | 0.0859 | 2.65 | 4.33 |

## h. Anomalies

- layer 0 alone costs 0.142 nats, 5.08 times the median layer
- the probe took 2520 of 24600 seconds, over the 10% allowed
