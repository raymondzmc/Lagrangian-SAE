# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s0

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s0
- parent: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: af68b70d9c
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The tracked cut-off baseline on Qwen3-1.7B at its rate chosen on validation (seed 42: 0.5205 at 64 a layer at 1e-4, 0.3684 at 128 at 3e-5), for three-seed means against the frozen form. 128 a layer, seed 0.

**Predictions**

- between this seed's top-k with the correction and the frozen form
- the scale at scoring within 2% of 1
- under-trained

## c. Health flags

- reached the count: yes (active_count 3550 against K 3584, -1.0%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.345 against train_kl_window_mean 0.374 over the last 10% of steps (-7.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.375 | 0.421 [-10.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.346 | 0.396 [-12.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.345 | 0.396 [-12.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3550 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1950: output_share_from_bypass at 90% of its final value
- step 2150: spike: one training batch at 1.34 nats against a mean of 0.440 before it
- step 2300: spike: one training batch at 1.60 nats against a mean of 0.428 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 3350: spike: one training batch at 1.18 nats against a mean of 0.401 before it
- step 3600: correction_update_to_weight_ratio under 1e-4 from here on
- step 4600: best validation_kl on the probe batch: 0.338 nats
- step 4850: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.249 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.79 | - | 3310 | 0.733 | 0 | 0 |
| 10 | 2.14 | 2.85 | 3560 | 0.733 | 0.0801 | 0.000466 |
| 20 | 1.52 | 1.81 | 3980 | 0.713 | 0.232 | 0.00133 |
| 40 | 0.953 | 1.23 | 3630 | 0.727 | 0.524 | 0.00266 |
| 60 | 0.770 | 0.908 | 3600 | 0.736 | 0.786 | 0.00372 |
| 120 | 0.636 | 0.720 | 3470 | 0.736 | 1.48 | 0.00549 |
| 220 | 0.572 | 0.599 | 3460 | 0.734 | 2.32 | 0.00664 |
| 420 | 0.481 | 0.507 | 3530 | 0.738 | 3.47 | 0.00771 |
| 800 | 0.447 | 0.482 | 3530 | 0.741 | 5.13 | 0.00919 |
| 1450 | 0.412 | 0.456 | 3570 | 0.744 | 7.16 | 0.0107 |
| 2700 | 0.379 | 0.403 | 3540 | 0.741 | 9.48 | 0.0125 |
| 5000 | 0.345 | 0.373 | 3550 | 0.733 | 10.1 | 0.0129 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 115 | 0.597 | 0.164 | 0.239 | 0.0427 | 1.26 | 1.24 |
| 1 | 130 | 0.477 | 0.137 | 0.386 | 0.0359 | 1.53 | 1.28 |
| 2 | 131 | 0.614 | 0.133 | 0.253 | 0.0427 | 1.63 | 1.31 |
| 3 | 138 | 0.543 | 0.102 | 0.355 | 0.0497 | 1.61 | 1.35 |
| 4 | 140 | 0.666 | 0.114 | 0.220 | 0.0452 | 1.70 | 1.36 |
| 5 | 130 | 0.724 | 0.110 | 0.166 | 0.0503 | 1.57 | 1.36 |
| 6 | 128 | 0.757 | 0.107 | 0.136 | 0.0485 | 1.78 | 1.47 |
| 7 | 125 | 0.734 | 0.111 | 0.155 | 0.0405 | 1.77 | 1.53 |
| 8 | 125 | 0.755 | 0.102 | 0.143 | 0.0354 | 1.82 | 1.55 |
| 9 | 123 | 0.715 | 0.0885 | 0.196 | 0.0348 | 1.82 | 1.60 |
| 10 | 122 | 0.623 | 0.0693 | 0.308 | 0.0364 | 1.81 | 1.64 |
| 11 | 120 | 0.739 | 0.0766 | 0.185 | 0.0290 | 1.77 | 1.66 |
| 12 | 120 | 0.760 | 0.0812 | 0.159 | 0.0285 | 1.81 | 1.70 |
| 13 | 122 | 0.764 | 0.0783 | 0.158 | 0.0217 | 1.84 | 1.73 |
| 14 | 126 | 0.787 | 0.0698 | 0.143 | 0.0197 | 1.79 | 1.74 |
| 15 | 126 | 0.743 | 0.0658 | 0.191 | 0.0210 | 1.86 | 1.85 |
| 16 | 128 | 0.812 | 0.0401 | 0.147 | 0.0322 | 2.02 | 1.91 |
| 17 | 123 | 0.749 | 0.0298 | 0.221 | 0.0177 | 2.08 | 1.90 |
| 18 | 125 | 0.757 | 0.0251 | 0.218 | 0.0173 | 2.05 | 1.94 |
| 19 | 126 | 0.764 | 0.0170 | 0.219 | 0.0199 | 2.07 | 1.97 |
| 20 | 123 | 0.704 | 0.0133 | 0.283 | 0.0138 | 2.21 | 2.18 |
| 21 | 126 | 0.706 | 0.0102 | 0.284 | 0.0107 | 2.24 | 2.23 |
| 22 | 127 | 0.664 | 0.00864 | 0.327 | 0.00815 | 2.29 | 2.31 |
| 23 | 125 | 0.670 | 0.00771 | 0.322 | 0.00576 | 2.35 | 2.29 |
| 24 | 124 | 0.589 | 0.00571 | 0.406 | 0.00733 | 2.29 | 2.30 |
| 25 | 128 | 0.599 | 0.00478 | 0.396 | 0.00984 | 2.29 | 2.33 |
| 26 | 132 | 0.481 | 0.00352 | 0.515 | 0.0164 | 2.15 | 2.33 |
| 27 | 142 | 0.415 | 0.00113 | 0.584 | 0.0165 | 1.52 | 2.21 |

## h. Anomalies

- none flagged
