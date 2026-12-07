# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K4608-s1

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K4608-s1
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4604 against K 4608, -0.1%)
- NaN or spike: yes (0 non-finite values, 21 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.07% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.533 against train_kl_window_mean 0.554 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.556 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.544 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.544 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4604 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 950: spike: one training batch at 3.34 nats against a mean of 0.781 before it
- step 1100: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2750: spike: one training batch at 2.80 nats against a mean of 0.656 before it
- step 2850: spike: one training batch at 3.39 nats against a mean of 0.673 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.525 nats
- step 5000: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.310 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.68 | - | 4650 | 0.544 | 0 | 0 |
| 10 | 3.91 | 4.90 | 6820 | 0.571 | 0.169 | 0.00337 |
| 20 | 1.32 | 2.46 | 5880 | 0.644 | 0.483 | 0.00780 |
| 40 | 0.860 | 1.01 | 5090 | 0.707 | 1.01 | 0.0119 |
| 60 | 0.741 | 0.879 | 4510 | 0.717 | 1.47 | 0.0147 |
| 120 | 0.667 | 0.768 | 4630 | 0.712 | 3.31 | 0.0192 |
| 220 | 0.658 | 0.733 | 4460 | 0.702 | 5.82 | 0.0243 |
| 420 | 0.636 | 0.705 | 4560 | 0.708 | 9.35 | 0.0287 |
| 800 | 0.697 | 0.794 | 4660 | 0.709 | 14.6 | 0.0373 |
| 1450 | 0.918 | 0.841 | 4530 | 0.709 | 20.4 | 0.0478 |
| 2700 | 0.628 | 0.656 | 4590 | 0.688 | 24.6 | 0.0489 |
| 5000 | 0.544 | 0.554 | 4600 | 0.672 | 25.7 | 0.0482 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 114 | 0.329 | 0.403 | 0.268 | 0.148 | 3.96 | 3.97 |
| 1 | 147 | 0.348 | 0.433 | 0.219 | 0.0735 | 4.36 | 3.32 |
| 2 | 146 | 0.451 | 0.400 | 0.150 | 0.0243 | 4.27 | 3.21 |
| 3 | 147 | 0.580 | 0.270 | 0.150 | 0.0382 | 4.36 | 3.27 |
| 4 | 148 | 0.442 | 0.225 | 0.334 | 0.0256 | 4.26 | 3.37 |
| 5 | 137 | 0.508 | 0.192 | 0.300 | 0.0278 | 4.29 | 3.41 |
| 6 | 132 | 0.546 | 0.179 | 0.275 | 0.0384 | 4.09 | 3.41 |
| 7 | 131 | 0.624 | 0.211 | 0.164 | 0.0246 | 4.10 | 3.49 |
| 8 | 125 | 0.668 | 0.196 | 0.136 | 0.0288 | 4.00 | 3.48 |
| 9 | 125 | 0.652 | 0.195 | 0.152 | 0.0287 | 3.83 | 3.44 |
| 10 | 124 | 0.638 | 0.196 | 0.166 | 0.0326 | 3.96 | 3.40 |
| 11 | 123 | 0.633 | 0.197 | 0.171 | 0.0304 | 3.98 | 3.39 |
| 12 | 124 | 0.636 | 0.188 | 0.176 | 0.0312 | 4.04 | 3.40 |
| 13 | 123 | 0.652 | 0.202 | 0.146 | 0.0307 | 3.93 | 3.39 |
| 14 | 125 | 0.653 | 0.205 | 0.142 | 0.0297 | 4.06 | 3.40 |
| 15 | 125 | 0.678 | 0.207 | 0.115 | 0.0283 | 4.06 | 3.43 |
| 16 | 127 | 0.623 | 0.190 | 0.187 | 0.0253 | 4.03 | 3.48 |
| 17 | 126 | 0.658 | 0.205 | 0.137 | 0.0246 | 4.10 | 3.55 |
| 18 | 127 | 0.695 | 0.199 | 0.105 | 0.0250 | 4.07 | 3.59 |
| 19 | 128 | 0.665 | 0.163 | 0.173 | 0.0222 | 4.14 | 3.64 |
| 20 | 125 | 0.715 | 0.166 | 0.120 | 0.0213 | 4.34 | 3.66 |
| 21 | 126 | 0.763 | 0.156 | 0.0819 | 0.0257 | 4.36 | 3.71 |
| 22 | 124 | 0.752 | 0.123 | 0.125 | 0.0313 | 4.48 | 3.86 |
| 23 | 121 | 0.729 | 0.0943 | 0.176 | 0.0307 | 4.52 | 3.97 |
| 24 | 121 | 0.698 | 0.0726 | 0.229 | 0.0232 | 4.54 | 4.04 |
| 25 | 123 | 0.750 | 0.0689 | 0.181 | 0.0224 | 4.64 | 4.11 |
| 26 | 124 | 0.733 | 0.0600 | 0.207 | 0.0191 | 4.69 | 4.17 |
| 27 | 125 | 0.746 | 0.0543 | 0.200 | 0.0205 | 4.71 | 4.23 |
| 28 | 125 | 0.735 | 0.0428 | 0.222 | 0.0217 | 4.69 | 4.28 |
| 29 | 124 | 0.696 | 0.0355 | 0.269 | 0.0169 | 4.69 | 4.32 |
| 30 | 121 | 0.655 | 0.0299 | 0.315 | 0.0170 | 4.75 | 4.36 |
| 31 | 121 | 0.664 | 0.0264 | 0.309 | 0.0245 | 4.69 | 4.39 |
| 32 | 123 | 0.699 | 0.0265 | 0.275 | 0.0268 | 4.78 | 4.47 |
| 33 | 122 | 0.633 | 0.0219 | 0.345 | 0.0220 | 4.60 | 4.51 |
| 34 | 132 | 0.379 | 0.0135 | 0.607 | 0.0433 | 4.40 | 4.46 |
| 35 | 140 | 0.634 | 0.00529 | 0.360 | 0.0507 | 3.25 | 4.28 |

## h. Anomalies

- layer 0 alone costs 0.148 nats, 5.51 times the median layer
- the probe took 2670 of 25200 seconds, over the 10% allowed
