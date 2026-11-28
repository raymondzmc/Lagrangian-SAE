# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the correction's rate is 0.0003 in place of 1e-4
- config diff from the parent:
  - optim.lr: 0.0001 -> 0.0003

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline: an untrained magnitude cut-off per layer, calibrated so each layer keeps 64 neurons a token on average, with the trained correction. It is the kept form with its thresholds left at 1 and no multiplier, so the count varies from token to token and nothing about the selection is trained. Round 3 found that most of the lead over top-k comes from the count being free to vary (one trained threshold a layer: 0.3906 at 64 a layer against top-k's 0.4304 and the kept form's 0.3581).

**Predictions**

- between top-k with the correction (0.4304) and the kept form (0.3581 at kernel width 0.2); at 64 a layer about 0.39
- 1e-4 is the best of the three rates, as for the other two arms (this run is worse than the run at 1e-4)
- the scale for exactly K stays within 2% of 1 (the count is where calibration put it)
- still improving at the end (under-trained), as every run on this model

## c. Health flags

- reached the count: no (active_count 3521 against K 1792, +96.5%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.363 against train_kl_window_mean 0.371 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.462 | 0.430 [+7.3%] | - | 0.358 [+28.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.437 | 0.422 [+3.5%] | - | 0.341 [+28.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.356 | 0.422 [-15.7%] | - | 0.345 [+3.2%] |
| active_count, final step (neurons per token; nearer K is better) | 3521 | 1792 | - | 1776 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 100: spike: one training batch at 2.20 nats against a mean of 0.643 before it
- step 430: spike: one training batch at 1.56 nats against a mean of 0.625 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 1900: spike: one training batch at 1.42 nats against a mean of 0.589 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 5000: best validation_kl on the probe batch: 0.356 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.199 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000267)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | 0.673 | 0 | 0 |
| 10 | 1.88 | 1.82 | 2640 | 0.618 | 0.419 | 0.00751 |
| 20 | 0.921 | 1.10 | 2740 | 0.609 | 0.968 | 0.0152 |
| 40 | 0.664 | 0.733 | 2840 | 0.598 | 1.92 | 0.0209 |
| 60 | 0.613 | 0.637 | 2820 | 0.600 | 2.88 | 0.0237 |
| 120 | 0.916 | 0.957 | 3460 | 0.508 | 10.0 | 0.0506 |
| 220 | 0.693 | 0.670 | 3630 | 0.485 | 13.6 | 0.0560 |
| 420 | 0.659 | 0.625 | 3730 | 0.472 | 18.8 | 0.0643 |
| 800 | 0.643 | 0.690 | 3970 | 0.444 | 25.8 | 0.0772 |
| 1450 | 0.574 | 0.582 | 4020 | 0.438 | 33.8 | 0.0877 |
| 2700 | 0.505 | 0.499 | 3870 | 0.455 | 41.3 | 0.0996 |
| 5000 | 0.356 | 0.368 | 3520 | 0.494 | 42.8 | 0.102 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.2 | 0.356 | 0.496 | 0.147 | 0.164 | 6.77 | 4.84 |
| 1 | 108 | 0.387 | 0.449 | 0.164 | 0.201 | 8.35 | 5.81 |
| 2 | 109 | 0.415 | 0.431 | 0.154 | 0.192 | 8.52 | 5.94 |
| 3 | 104 | 0.499 | 0.365 | 0.136 | 0.129 | 8.48 | 6.00 |
| 4 | 118 | 0.564 | 0.333 | 0.103 | 0.142 | 8.35 | 6.09 |
| 5 | 119 | 0.553 | 0.339 | 0.108 | 0.144 | 8.40 | 6.01 |
| 6 | 118 | 0.591 | 0.331 | 0.0782 | 0.150 | 8.77 | 6.08 |
| 7 | 105 | 0.586 | 0.311 | 0.103 | 0.126 | 8.57 | 6.09 |
| 8 | 103 | 0.586 | 0.313 | 0.101 | 0.136 | 8.63 | 6.06 |
| 9 | 97.4 | 0.581 | 0.292 | 0.127 | 0.123 | 8.08 | 6.08 |
| 10 | 96.5 | 0.544 | 0.271 | 0.184 | 0.115 | 7.98 | 6.25 |
| 11 | 108 | 0.593 | 0.276 | 0.131 | 0.0848 | 8.15 | 6.35 |
| 12 | 117 | 0.596 | 0.267 | 0.137 | 0.0880 | 8.15 | 6.37 |
| 13 | 119 | 0.600 | 0.269 | 0.131 | 0.0911 | 8.23 | 6.51 |
| 14 | 128 | 0.618 | 0.253 | 0.129 | 0.0874 | 8.14 | 6.61 |
| 15 | 122 | 0.587 | 0.236 | 0.176 | 0.0991 | 8.03 | 6.93 |
| 16 | 108 | 0.657 | 0.187 | 0.156 | 0.0840 | 7.70 | 7.20 |
| 17 | 120 | 0.694 | 0.152 | 0.154 | 0.0543 | 7.94 | 7.38 |
| 18 | 117 | 0.693 | 0.145 | 0.162 | 0.0453 | 8.10 | 7.79 |
| 19 | 111 | 0.697 | 0.120 | 0.183 | 0.0525 | 7.98 | 8.18 |
| 20 | 118 | 0.683 | 0.0986 | 0.219 | 0.0408 | 7.91 | 8.24 |
| 21 | 124 | 0.668 | 0.0715 | 0.260 | 0.0356 | 7.74 | 8.30 |
| 22 | 154 | 0.639 | 0.0648 | 0.297 | 0.0242 | 8.00 | 8.18 |
| 23 | 170 | 0.645 | 0.0629 | 0.292 | 0.0203 | 8.29 | 8.18 |
| 24 | 192 | 0.597 | 0.0532 | 0.349 | 0.0198 | 8.32 | 8.38 |
| 25 | 219 | 0.619 | 0.0579 | 0.323 | 0.0187 | 8.36 | 8.74 |
| 26 | 216 | 0.600 | 0.0567 | 0.343 | 0.0491 | 7.82 | 9.06 |
| 27 | 138 | 0.395 | 0.0322 | 0.573 | 0.251 | 6.52 | 8.89 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [25, 26]
- the mask needs a scale of 1.54 on its selection numbers to keep exactly K
