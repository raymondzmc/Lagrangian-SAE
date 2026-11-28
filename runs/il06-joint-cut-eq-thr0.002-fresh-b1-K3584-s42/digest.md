# Digest: il06-joint-cut-eq-thr0.002-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-eq-thr0.002-fresh-b1-K3584-s42
- parent: il06-joint-cut-eq-thr0.005-fresh-b1-K3584-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' rate is 0.002 in place of 0.005, with the count held from both sides
- config diff from the parent:
  - optim.lr: 0.005 -> 0.002

## b. Hypothesis and predictions

**Hypothesis**

At 64 a layer the rate 0.002 lost to 0.005 because the count fell 6.6% under K; with the count held from both sides that cannot happen, and the trend at higher rates (0.01 worse than 0.005, 0.02 worse than 0.005) says slower thresholds select better. At 128 a layer, seed 42: baseline 0.3339, kept form 0.2898 (13.2% lower); the pass line is 0.2838, 2.1% under the kept form. This arm's own noise between data orders is about 0.3% (B1), so differences of 1% between its variants at one seed can be read.

**Predictions**

- the count ends within 0.5% of K (no sag at the slow rate)
- below the two-sided run at rate 0.005 by 1% or more
- if it is above it, 0.005 is the best rate for a reason other than the count

## c. Health flags

- reached the count: no (active_count 3254 against K 3584, -9.2%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.09% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.294 against train_kl_window_mean 0.299 over the last 10% of steps (-1.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.298 | 0.334 [-10.7%] | - | 0.290 [+2.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.282 | 0.318 [-11.3%] | - | 0.274 [+3.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.293 | 0.318 [-8.0%] | - | 0.277 [+5.6%] |
| active_count, final step (neurons per token; nearer K is better) | 3254 | 3584 | - | 3541 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 340: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 1.74 nats against a mean of 0.450 before it
- step 1000: spike: one training batch at 1.30 nats against a mean of 0.474 before it
- step 1750: spike: one training batch at 1.29 nats against a mean of 0.389 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4250: best validation_kl on the probe batch: 0.284 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.766) from here on
- step 5000: kept set never stops changing (final rate 0.211 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000122)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.43 | 1.22 | 4270 | 0.241 | 0.000353 | 0.723 | 0.164 | 0.00318 |
| 20 | 0.852 | 0.885 | 4310 | 0.488 | 0.000905 | 0.724 | 0.390 | 0.00695 |
| 40 | 0.565 | 0.609 | 4400 | 0.941 | 0.00225 | 0.728 | 0.800 | 0.0119 |
| 60 | 0.494 | 0.517 | 4380 | 1.42 | 0.00499 | 0.727 | 1.19 | 0.0143 |
| 120 | 0.454 | 0.480 | 4220 | 2.66 | 0.0394 | 0.733 | 2.71 | 0.0207 |
| 220 | 0.506 | 0.483 | 3550 | 3.42 | 0.136 | 0.734 | 4.59 | 0.0280 |
| 420 | 0.497 | 0.495 | 3040 | 1.69 | 0.278 | 0.686 | 7.16 | 0.0362 |
| 800 | 0.404 | 0.450 | 3870 | -1.66 | 0.169 | 0.726 | 10.2 | 0.0433 |
| 1450 | 0.419 | 0.447 | 3120 | -1.62 | 0.332 | 0.684 | 13.8 | 0.0537 |
| 2700 | 0.341 | 0.361 | 4260 | -1.03 | 0.158 | 0.696 | 16.8 | 0.0591 |
| 5000 | 0.293 | 0.307 | 3250 | 0.766 | 0.258 | 0.676 | 17.3 | 0.0616 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 90.0 | 0.473 | 0.335 | 0.193 | 0.0921 | 0.149 | 2.62 | 2.13 |
| 1 | 90.3 | 0.436 | 0.312 | 0.252 | 0.0872 | 0.223 | 3.17 | 2.56 |
| 2 | 80.8 | 0.467 | 0.306 | 0.227 | 0.0759 | 0.259 | 3.30 | 2.73 |
| 3 | 77.5 | 0.541 | 0.259 | 0.200 | 0.0637 | 0.274 | 3.34 | 2.81 |
| 4 | 80.1 | 0.599 | 0.259 | 0.142 | 0.0630 | 0.296 | 3.28 | 2.86 |
| 5 | 88.9 | 0.600 | 0.259 | 0.140 | 0.0613 | 0.296 | 3.29 | 2.81 |
| 6 | 92.7 | 0.653 | 0.248 | 0.0990 | 0.0536 | 0.302 | 3.44 | 2.90 |
| 7 | 81.8 | 0.640 | 0.236 | 0.124 | 0.0413 | 0.308 | 3.41 | 2.94 |
| 8 | 85.6 | 0.642 | 0.234 | 0.123 | 0.0344 | 0.308 | 3.47 | 2.94 |
| 9 | 89.2 | 0.633 | 0.213 | 0.154 | 0.0320 | 0.266 | 3.33 | 2.96 |
| 10 | 94.5 | 0.585 | 0.198 | 0.217 | 0.0336 | 0.228 | 3.26 | 3.01 |
| 11 | 91.7 | 0.645 | 0.200 | 0.155 | 0.0307 | 0.231 | 3.33 | 3.03 |
| 12 | 92.2 | 0.636 | 0.199 | 0.165 | 0.0281 | 0.239 | 3.37 | 3.06 |
| 13 | 93.4 | 0.647 | 0.197 | 0.156 | 0.0234 | 0.270 | 3.41 | 3.12 |
| 14 | 105 | 0.662 | 0.182 | 0.156 | 0.0248 | 0.268 | 3.40 | 3.18 |
| 15 | 102 | 0.624 | 0.170 | 0.205 | 0.0312 | 0.246 | 3.38 | 3.29 |
| 16 | 122 | 0.717 | 0.124 | 0.159 | 0.0364 | 0.159 | 3.32 | 3.43 |
| 17 | 117 | 0.713 | 0.108 | 0.179 | 0.0258 | 0.229 | 3.50 | 3.49 |
| 18 | 126 | 0.721 | 0.0992 | 0.180 | 0.0248 | 0.199 | 3.44 | 3.54 |
| 19 | 134 | 0.723 | 0.0772 | 0.199 | 0.0291 | 0.143 | 3.33 | 3.63 |
| 20 | 137 | 0.697 | 0.0635 | 0.239 | 0.0213 | 0.170 | 3.24 | 3.63 |
| 21 | 146 | 0.683 | 0.0442 | 0.273 | 0.0174 | 0.185 | 3.17 | 3.58 |
| 22 | 156 | 0.646 | 0.0379 | 0.316 | 0.0109 | 0.308 | 3.22 | 3.48 |
| 23 | 163 | 0.666 | 0.0351 | 0.299 | 0.00876 | 0.380 | 3.29 | 3.44 |
| 24 | 174 | 0.613 | 0.0270 | 0.360 | 0.00835 | 0.393 | 3.30 | 3.44 |
| 25 | 189 | 0.633 | 0.0284 | 0.338 | 0.00841 | 0.365 | 3.32 | 3.52 |
| 26 | 197 | 0.638 | 0.0263 | 0.335 | 0.0157 | 0.255 | 3.15 | 3.59 |
| 27 | 158 | 0.433 | 0.0116 | 0.555 | 0.0306 | 0.262 | 2.43 | 3.47 |

## h. Anomalies

- the mask needs a scale of 0.941 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.501
