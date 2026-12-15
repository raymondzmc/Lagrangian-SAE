# Digest: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K9216-s1

## a. Header

- run: il8-topk-rcorr-rank1-fresh-b1-lr3e-05-clip10-K9216-s1
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s1
- git commit: 9ad152ae29
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.95% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.443 against train_kl_window_mean 0.495 over the last 10% of steps (-10.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.489 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.437 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.437 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9216 | - | - | - |
| trained numbers (count) | 1209286656 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 700: spike: one training batch at 2.32 nats against a mean of 0.777 before it
- step 1150: output_share_from_bypass at 90% of its final value
- step 2000: bypass matrix at 90% of its final norm
- step 2050: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 1.90 nats against a mean of 0.656 before it
- step 3900: spike: one training batch at 1.55 nats against a mean of 0.505 before it
- step 4950: best validation_kl on the probe batch: 0.433 nats
- step 5000: kept set never stops changing (final rate 0.274 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.08 | - | 9220 | 1.00 | 0 | 0 |
| 10 | 1.85 | 3.38 | 9220 | 1.00 | 0.190 | 0.00316 |
| 20 | 0.882 | 1.31 | 9220 | 1.00 | 0.506 | 0.00758 |
| 40 | 0.629 | 0.736 | 9220 | 1.00 | 1.29 | 0.0130 |
| 60 | 0.642 | 0.745 | 9220 | 1.00 | 2.18 | 0.0163 |
| 120 | 0.686 | 0.817 | 9220 | 1.00 | 5.23 | 0.0236 |
| 220 | 0.699 | 0.794 | 9220 | 1.00 | 8.66 | 0.0306 |
| 420 | 0.663 | 0.704 | 9220 | 1.00 | 12.5 | 0.0340 |
| 800 | 0.731 | 0.765 | 9220 | 1.00 | 17.4 | 0.0410 |
| 1450 | 0.609 | 0.715 | 9220 | 1.00 | 22.3 | 0.0464 |
| 2700 | 0.537 | 0.598 | 9220 | 1.00 | 26.8 | 0.0493 |
| 5000 | 0.437 | 0.491 | 9220 | 1.00 | 27.8 | 0.0490 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.327 | 0.418 | 0.255 | 0.116 | 4.45 | 4.36 |
| 1 | 256 | 0.349 | 0.420 | 0.230 | 0.0295 | 4.49 | 3.71 |
| 2 | 256 | 0.483 | 0.360 | 0.157 | 0.0299 | 4.27 | 3.64 |
| 3 | 256 | 0.544 | 0.305 | 0.151 | 0.0317 | 4.54 | 3.70 |
| 4 | 256 | 0.449 | 0.250 | 0.301 | 0.0293 | 4.61 | 3.83 |
| 5 | 256 | 0.516 | 0.209 | 0.274 | 0.0271 | 4.63 | 3.93 |
| 6 | 256 | 0.554 | 0.197 | 0.249 | 0.0305 | 4.53 | 3.97 |
| 7 | 256 | 0.626 | 0.226 | 0.148 | 0.0229 | 4.57 | 4.02 |
| 8 | 256 | 0.671 | 0.207 | 0.121 | 0.0264 | 4.56 | 4.06 |
| 9 | 256 | 0.653 | 0.208 | 0.139 | 0.0258 | 4.55 | 4.06 |
| 10 | 256 | 0.645 | 0.206 | 0.148 | 0.0312 | 4.56 | 4.06 |
| 11 | 256 | 0.636 | 0.211 | 0.154 | 0.0264 | 4.55 | 4.05 |
| 12 | 256 | 0.642 | 0.201 | 0.157 | 0.0259 | 4.57 | 4.06 |
| 13 | 256 | 0.658 | 0.210 | 0.132 | 0.0248 | 4.65 | 4.04 |
| 14 | 256 | 0.657 | 0.217 | 0.127 | 0.0262 | 4.70 | 4.05 |
| 15 | 256 | 0.682 | 0.216 | 0.103 | 0.0222 | 4.73 | 4.06 |
| 16 | 256 | 0.635 | 0.200 | 0.165 | 0.0192 | 4.75 | 4.10 |
| 17 | 256 | 0.667 | 0.212 | 0.121 | 0.0188 | 4.72 | 4.13 |
| 18 | 256 | 0.702 | 0.204 | 0.0936 | 0.0182 | 4.58 | 4.16 |
| 19 | 256 | 0.680 | 0.165 | 0.155 | 0.0148 | 4.60 | 4.19 |
| 20 | 256 | 0.724 | 0.168 | 0.107 | 0.0157 | 4.73 | 4.22 |
| 21 | 256 | 0.768 | 0.158 | 0.0741 | 0.0142 | 4.71 | 4.26 |
| 22 | 256 | 0.762 | 0.124 | 0.113 | 0.0173 | 4.68 | 4.34 |
| 23 | 256 | 0.742 | 0.0971 | 0.161 | 0.0196 | 4.71 | 4.40 |
| 24 | 256 | 0.715 | 0.0759 | 0.209 | 0.0140 | 4.71 | 4.43 |
| 25 | 256 | 0.766 | 0.0705 | 0.164 | 0.0133 | 4.76 | 4.44 |
| 26 | 256 | 0.749 | 0.0619 | 0.189 | 0.0120 | 4.80 | 4.45 |
| 27 | 256 | 0.766 | 0.0540 | 0.180 | 0.0104 | 4.82 | 4.47 |
| 28 | 256 | 0.756 | 0.0413 | 0.202 | 0.0134 | 4.81 | 4.48 |
| 29 | 256 | 0.718 | 0.0339 | 0.248 | 0.0105 | 4.82 | 4.49 |
| 30 | 256 | 0.683 | 0.0276 | 0.290 | 0.0109 | 4.85 | 4.51 |
| 31 | 256 | 0.694 | 0.0239 | 0.282 | 0.0126 | 4.86 | 4.53 |
| 32 | 256 | 0.728 | 0.0230 | 0.249 | 0.0160 | 4.89 | 4.57 |
| 33 | 256 | 0.665 | 0.0186 | 0.316 | 0.0144 | 4.80 | 4.59 |
| 34 | 256 | 0.420 | 0.0121 | 0.568 | 0.0368 | 4.60 | 4.54 |
| 35 | 256 | 0.631 | 0.00546 | 0.364 | 0.0350 | 3.53 | 4.34 |

## h. Anomalies

- layer 0 alone costs 0.116 nats, 5.25 times the median layer
- the probe took 1050 of 3700 seconds, over the 10% allowed
