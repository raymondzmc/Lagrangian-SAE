# Digest: il06-random-rcorr-K4312-s42

## a. Header

- run: il06-random-rcorr-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the 154 neurons kept in each layer are drawn at random per token in place of the 154 largest; the correction trains as in the baseline
- config diff from the parent:
  - trainable.mask.score: magnitude -> random
  - trainable.mask.seed: 0 -> 42

## b. Hypothesis and predictions

**Hypothesis**

Tests B from the other side: how much any selection matters under the correction. Between this run and the baseline lies everything a better selection could gain or lose.

**Predictions**

- B true: validation KL within 15% of the baseline's, so no selection rule can beat top-k by 15% here
- B false: KL close to the run with no neurons kept and far above the baseline
- output_share_from_kept_neurons far below the baseline's (random neurons are mostly near their mean)

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.39% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.41 against train_kl_window_mean 1.46 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.45 | 0.309 [+368.3%] | 0.611 [+137.1%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.43 | 0.294 [+386.3%] | 0.590 [+142.6%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 1.40 | 0.294 [+376.5%] | 0.600 [+133.8%] | - |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 10: kept set changes by under 0.001 per 100 steps from here on
- step 2000: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2950: bypass matrix at 90% of its final norm
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 1.40 nats

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 8.55 | - | 4310 | 0.0257 | 0 | 0 |
| 10 | 6.27 | 7.12 | 4310 | 0.0257 | 0.163 | 0.0111 |
| 20 | 5.32 | 5.58 | 4310 | 0.0257 | 0.451 | 0.0284 |
| 40 | 4.98 | 4.90 | 4310 | 0.0257 | 0.907 | 0.0494 |
| 60 | 4.80 | 4.85 | 4310 | 0.0257 | 1.17 | 0.0609 |
| 120 | 3.71 | 3.76 | 4310 | 0.0257 | 1.76 | 0.0687 |
| 220 | 2.61 | 2.58 | 4310 | 0.0257 | 3.12 | 0.0873 |
| 420 | 2.26 | 2.16 | 4310 | 0.0257 | 4.95 | 0.111 |
| 800 | 1.98 | 1.99 | 4310 | 0.0257 | 7.30 | 0.141 |
| 1450 | 1.75 | 1.78 | 4310 | 0.0257 | 10.1 | 0.169 |
| 2700 | 1.58 | 1.61 | 4310 | 0.0257 | 13.1 | 0.192 |
| 5000 | 1.40 | 1.47 | 4310 | 0.0257 | 14.5 | 0.203 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.111 | 0.645 | 0.244 | 1.62 | 3.01 | 3.31 |
| 1 | 154 | 0.0886 | 0.611 | 0.300 | 4.41 | 2.39 | 2.75 |
| 2 | 154 | 0.588 | 0.309 | 0.103 | 3.22 | 3.06 | 2.57 |
| 3 | 154 | 0.135 | 0.593 | 0.272 | 0.234 | 2.37 | 3.10 |
| 4 | 154 | 0.169 | 0.608 | 0.223 | 0.213 | 2.70 | 3.09 |
| 5 | 154 | 0.203 | 0.543 | 0.255 | 0.150 | 2.50 | 2.97 |
| 6 | 154 | 0.225 | 0.579 | 0.196 | 0.133 | 2.72 | 3.02 |
| 7 | 154 | 0.226 | 0.536 | 0.238 | 0.105 | 2.54 | 3.00 |
| 8 | 154 | 0.236 | 0.535 | 0.229 | 0.0903 | 2.60 | 3.00 |
| 9 | 154 | 0.209 | 0.492 | 0.299 | 0.0856 | 2.50 | 3.16 |
| 10 | 154 | 0.199 | 0.400 | 0.401 | 0.0856 | 2.44 | 3.26 |
| 11 | 154 | 0.210 | 0.460 | 0.330 | 0.0610 | 2.62 | 3.36 |
| 12 | 154 | 0.231 | 0.494 | 0.275 | 0.0532 | 2.51 | 3.41 |
| 13 | 154 | 0.218 | 0.476 | 0.306 | 0.0469 | 2.53 | 3.47 |
| 14 | 154 | 0.217 | 0.487 | 0.296 | 0.0506 | 2.54 | 3.49 |
| 15 | 154 | 0.202 | 0.444 | 0.354 | 0.0608 | 2.49 | 3.78 |
| 16 | 154 | 0.224 | 0.404 | 0.372 | 0.119 | 2.77 | 4.15 |
| 17 | 154 | 0.200 | 0.341 | 0.459 | 0.0936 | 2.89 | 4.40 |
| 18 | 154 | 0.199 | 0.327 | 0.474 | 0.102 | 2.96 | 4.90 |
| 19 | 154 | 0.195 | 0.286 | 0.519 | 0.169 | 3.02 | 5.51 |
| 20 | 154 | 0.168 | 0.247 | 0.585 | 0.152 | 3.21 | 6.07 |
| 21 | 154 | 0.143 | 0.193 | 0.665 | 0.186 | 3.06 | 6.64 |
| 22 | 154 | 0.114 | 0.154 | 0.731 | 0.154 | 3.17 | 6.88 |
| 23 | 154 | 0.110 | 0.156 | 0.733 | 0.142 | 3.00 | 7.01 |
| 24 | 154 | 0.0901 | 0.119 | 0.791 | 0.132 | 2.64 | 7.23 |
| 25 | 154 | 0.101 | 0.127 | 0.772 | 0.116 | 2.92 | 7.48 |
| 26 | 154 | 0.115 | 0.114 | 0.770 | 0.198 | 2.83 | 8.03 |
| 27 | 154 | 0.0591 | 0.0509 | 0.890 | 0.386 | 2.61 | 7.99 |

## h. Anomalies

- layer 1 alone costs 4.41 nats, 33.1 times the median layer
- layers whose output is more than half bypass: [0, 1, 3, 4, 5, 6, 7, 8]
