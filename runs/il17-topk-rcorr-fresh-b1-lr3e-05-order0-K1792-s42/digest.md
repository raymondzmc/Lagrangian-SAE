# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-order0-K1792-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-order0-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: e079f45bd4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the data order is 0 in place of 42; the seed stays 42 (64 neurons a layer; the correction at 3e-05)
- config diff from the parent:
  - data.order_seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The paired noise on Qwen3-1.7B at the rate without spikes. At 1e-4 and 64 a layer the data order moved the run by 4.7% (0.5480 and 0.5739), with 13 and 25 spike windows; at 3e-5 there was none, so the noise should be smaller there. No new method. At 64 the two orders at each rate also decide the baseline's rate: the mean at 1e-4 is 0.5610.

**Predictions**

- within 2% of the reference (0.5689): less than half the noise at 1e-4
- no spike windows
- the mean of the two orders at 3e-5 is within 2.4% of the mean at 1e-4 (0.5610): the two rates are not distinguishable at 64, and the lower mean is taken

Nothing in this arm draws random numbers, so this run is also the baseline's seed 0 at this rate (seed and data order were one number in every run on Qwen3-0.6B).

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.74% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.529 against train_kl_window_mean 0.560 over the last 10% of steps (-5.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.563 | 0.548 [+2.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.530 | 0.510 [+3.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.530 | 0.510 [+3.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1950: spike: one training batch at 1.42 nats against a mean of 0.658 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2600: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 3700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4200: spike: one training batch at 2.56 nats against a mean of 0.565 before it
- step 4350: spike: one training batch at 1.20 nats against a mean of 0.558 before it
- step 4500: best validation_kl on the probe batch: 0.521 nats
- step 5000: kept set never stops changing (final rate 0.274 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.12 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 4.21 | 4.64 | 1790 | 1.00 | 0.0878 | 0.000558 |
| 20 | 3.36 | 3.54 | 1790 | 1.00 | 0.257 | 0.00158 |
| 40 | 2.17 | 2.54 | 1790 | 1.00 | 0.573 | 0.00328 |
| 60 | 1.38 | 1.73 | 1790 | 1.00 | 0.833 | 0.00474 |
| 120 | 0.964 | 1.12 | 1790 | 1.00 | 1.47 | 0.00691 |
| 220 | 0.819 | 0.942 | 1790 | 1.00 | 2.22 | 0.00801 |
| 420 | 0.752 | 0.804 | 1790 | 1.00 | 3.36 | 0.00953 |
| 800 | 0.674 | 0.735 | 1790 | 1.00 | 4.99 | 0.0109 |
| 1450 | 0.620 | 0.677 | 1790 | 1.00 | 7.06 | 0.0126 |
| 2700 | 0.555 | 0.593 | 1790 | 1.00 | 9.34 | 0.0143 |
| 5000 | 0.530 | 0.559 | 1790 | 1.00 | 10.2 | 0.0153 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.605 | 0.140 | 0.255 | 0.0684 | 0.730 | 0.695 |
| 1 | 64.0 | 0.466 | 0.132 | 0.401 | 0.0485 | 1.13 | 1.04 |
| 2 | 64.0 | 0.601 | 0.140 | 0.259 | 0.0610 | 1.44 | 1.17 |
| 3 | 64.0 | 0.529 | 0.113 | 0.358 | 0.0592 | 1.44 | 1.26 |
| 4 | 64.0 | 0.661 | 0.122 | 0.217 | 0.0617 | 1.62 | 1.26 |
| 5 | 64.0 | 0.717 | 0.116 | 0.167 | 0.0594 | 1.48 | 1.26 |
| 6 | 64.0 | 0.749 | 0.111 | 0.140 | 0.0502 | 1.73 | 1.31 |
| 7 | 64.0 | 0.733 | 0.111 | 0.156 | 0.0451 | 1.66 | 1.35 |
| 8 | 64.0 | 0.749 | 0.104 | 0.146 | 0.0389 | 1.71 | 1.38 |
| 9 | 64.0 | 0.705 | 0.0912 | 0.204 | 0.0375 | 1.68 | 1.44 |
| 10 | 64.0 | 0.600 | 0.0744 | 0.326 | 0.0369 | 1.69 | 1.49 |
| 11 | 64.0 | 0.716 | 0.0839 | 0.200 | 0.0313 | 1.61 | 1.51 |
| 12 | 64.0 | 0.734 | 0.0911 | 0.175 | 0.0290 | 1.65 | 1.57 |
| 13 | 64.0 | 0.736 | 0.0881 | 0.176 | 0.0225 | 1.72 | 1.61 |
| 14 | 64.0 | 0.755 | 0.0812 | 0.164 | 0.0213 | 1.72 | 1.65 |
| 15 | 64.0 | 0.706 | 0.0754 | 0.219 | 0.0238 | 1.80 | 1.80 |
| 16 | 64.0 | 0.782 | 0.0469 | 0.171 | 0.0407 | 2.07 | 1.89 |
| 17 | 64.0 | 0.720 | 0.0347 | 0.245 | 0.0213 | 2.14 | 1.88 |
| 18 | 64.0 | 0.721 | 0.0301 | 0.249 | 0.0224 | 2.13 | 1.97 |
| 19 | 64.0 | 0.727 | 0.0213 | 0.252 | 0.0287 | 2.21 | 2.04 |
| 20 | 64.0 | 0.664 | 0.0167 | 0.319 | 0.0215 | 2.46 | 2.37 |
| 21 | 64.0 | 0.664 | 0.0134 | 0.323 | 0.0210 | 2.50 | 2.47 |
| 22 | 64.0 | 0.621 | 0.0114 | 0.368 | 0.0176 | 2.59 | 2.64 |
| 23 | 64.0 | 0.628 | 0.0105 | 0.362 | 0.0161 | 2.64 | 2.64 |
| 24 | 64.0 | 0.537 | 0.00758 | 0.456 | 0.0205 | 2.50 | 2.65 |
| 25 | 64.0 | 0.543 | 0.00628 | 0.451 | 0.0281 | 2.54 | 2.71 |
| 26 | 64.0 | 0.421 | 0.00465 | 0.575 | 0.0411 | 2.34 | 2.74 |
| 27 | 64.0 | 0.381 | 0.00142 | 0.618 | 0.0594 | 1.61 | 2.58 |

## h. Anomalies

- none flagged
