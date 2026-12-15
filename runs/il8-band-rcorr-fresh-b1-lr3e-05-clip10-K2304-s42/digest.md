# Digest: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42

## a. Header

- run: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K2304-s42
- git commit: 31a71a3417
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 12332 against K 2304, +435.3%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.570 against train_kl_window_mean 0.645 over the last 10% of steps (-11.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.959 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.62 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.568 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 12332 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 750: spike: one training batch at 2.67 nats against a mean of 0.938 before it
- step 1400: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.17 nats against a mean of 0.886 before it
- step 1750: spike: one training batch at 2.40 nats against a mean of 0.927 before it
- step 2050: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4250: best validation_kl on the probe batch: 0.554 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.257 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.20 | - | 8080 | 0.0698 | 0 | 0 |
| 10 | 6.17 | 6.20 | 8210 | 0.0921 | 0.187 | 0.00718 |
| 20 | 5.60 | 5.67 | 6550 | 0.101 | 0.474 | 0.0177 |
| 40 | 2.79 | 3.54 | 6490 | 0.179 | 1.20 | 0.0244 |
| 60 | 1.74 | 2.04 | 6440 | 0.194 | 2.22 | 0.0297 |
| 120 | 1.23 | 1.34 | 7750 | 0.187 | 6.24 | 0.0416 |
| 220 | 0.992 | 1.17 | 7890 | 0.187 | 9.96 | 0.0487 |
| 420 | 0.892 | 1.00 | 8980 | 0.173 | 14.0 | 0.0528 |
| 800 | 0.832 | 0.937 | 10200 | 0.155 | 18.7 | 0.0624 |
| 1450 | 0.770 | 0.884 | 10800 | 0.152 | 23.7 | 0.0675 |
| 2700 | 0.709 | 0.753 | 12400 | 0.129 | 28.3 | 0.0740 |
| 5000 | 0.568 | 0.642 | 12300 | 0.124 | 29.5 | 0.0742 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 59.1 | 0.275 | 0.456 | 0.269 | 0.395 | 4.90 | 4.63 |
| 1 | 1480 | 0.298 | 0.482 | 0.221 | 0.138 | 4.70 | 3.80 |
| 2 | 2570 | 0.406 | 0.422 | 0.172 | 0.0446 | 4.78 | 3.74 |
| 3 | 1490 | 0.495 | 0.348 | 0.157 | 0.0311 | 4.78 | 3.78 |
| 4 | 537 | 0.433 | 0.275 | 0.292 | 0.0365 | 4.83 | 3.89 |
| 5 | 144 | 0.482 | 0.242 | 0.276 | 0.0308 | 4.82 | 3.98 |
| 6 | 115 | 0.716 | 0.141 | 0.143 | 0.0493 | 4.72 | 4.04 |
| 7 | 98.1 | 0.586 | 0.260 | 0.154 | 0.0263 | 4.84 | 4.10 |
| 8 | 106 | 0.634 | 0.238 | 0.129 | 0.0365 | 4.80 | 4.12 |
| 9 | 117 | 0.616 | 0.238 | 0.147 | 0.0298 | 4.86 | 4.13 |
| 10 | 135 | 0.606 | 0.233 | 0.161 | 0.0373 | 4.88 | 4.12 |
| 11 | 152 | 0.597 | 0.237 | 0.166 | 0.0353 | 4.85 | 4.12 |
| 12 | 178 | 0.598 | 0.230 | 0.173 | 0.0376 | 4.91 | 4.13 |
| 13 | 205 | 0.622 | 0.236 | 0.142 | 0.0314 | 4.95 | 4.13 |
| 14 | 237 | 0.630 | 0.239 | 0.132 | 0.0283 | 5.01 | 4.15 |
| 15 | 282 | 0.654 | 0.239 | 0.107 | 0.0324 | 5.05 | 4.15 |
| 16 | 313 | 0.616 | 0.211 | 0.173 | 0.0251 | 5.05 | 4.17 |
| 17 | 346 | 0.649 | 0.222 | 0.129 | 0.0245 | 5.04 | 4.19 |
| 18 | 358 | 0.688 | 0.216 | 0.0958 | 0.0257 | 4.84 | 4.20 |
| 19 | 354 | 0.661 | 0.178 | 0.161 | 0.0224 | 4.71 | 4.21 |
| 20 | 346 | 0.709 | 0.179 | 0.112 | 0.0214 | 4.86 | 4.23 |
| 21 | 323 | 0.754 | 0.171 | 0.0757 | 0.0267 | 4.87 | 4.29 |
| 22 | 317 | 0.740 | 0.138 | 0.122 | 0.0293 | 4.89 | 4.40 |
| 23 | 264 | 0.715 | 0.110 | 0.175 | 0.0338 | 4.98 | 4.52 |
| 24 | 242 | 0.685 | 0.0858 | 0.229 | 0.0240 | 5.03 | 4.59 |
| 25 | 222 | 0.739 | 0.0814 | 0.180 | 0.0283 | 5.08 | 4.67 |
| 26 | 198 | 0.713 | 0.0739 | 0.213 | 0.0213 | 5.13 | 4.73 |
| 27 | 184 | 0.719 | 0.0692 | 0.212 | 0.0226 | 5.17 | 4.79 |
| 28 | 171 | 0.694 | 0.0601 | 0.246 | 0.0259 | 5.18 | 4.88 |
| 29 | 141 | 0.643 | 0.0540 | 0.303 | 0.0231 | 5.15 | 4.93 |
| 30 | 130 | 0.593 | 0.0479 | 0.359 | 0.0227 | 5.19 | 4.97 |
| 31 | 117 | 0.589 | 0.0439 | 0.367 | 0.0235 | 5.16 | 5.02 |
| 32 | 109 | 0.625 | 0.0435 | 0.332 | 0.0272 | 5.21 | 5.17 |
| 33 | 101 | 0.550 | 0.0342 | 0.415 | 0.0246 | 4.97 | 5.23 |
| 34 | 97.5 | 0.284 | 0.0190 | 0.697 | 0.0410 | 4.77 | 5.34 |
| 35 | 97.6 | 0.204 | 0.0139 | 0.782 | 0.123 | 3.52 | 5.15 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [1, 2, 3, 4, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26]
- layer 0 alone costs 0.395 nats, 13.5 times the median layer
- the mask needs a scale of 2.19 on its selection numbers to keep exactly K
- the probe took 1080 of 3660 seconds, over the 10% allowed
