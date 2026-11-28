# Digest: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s0

## a. Header

- run: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s0
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The cut-off baseline's second and third seed at 128 a layer, at 1e-4 (the rate both other arms use on this model; if the grid on seed 42 picks another rate for this arm, these two are run again at it).

**Predictions**

- within 3% of seed 42
- between this seed's top-k with the correction and the kept form

## c. Health flags

- reached the count: no (active_count 5107 against K 3584, +42.5%)
- NaN or spike: yes (0 non-finite values, 20 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.71% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.261 against train_kl_window_mean 0.266 over the last 10% of steps (-1.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.310 | 0.338 [-8.3%] | - | 0.289 [+7.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.291 | 0.326 [-10.8%] | - | 0.281 [+3.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.259 | 0.326 [-20.8%] | - | 0.280 [-7.7%] |
| active_count, final step (neurons per token; nearer K is better) | 5107 | 3584 | - | 3514 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1150: spike: one training batch at 1.24 nats against a mean of 0.393 before it
- step 1650: spike: one training batch at 1.41 nats against a mean of 0.395 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 1900: re-mixing matrix at 90% of its final change
- step 1950: bypass matrix at 90% of its final norm
- step 3100: spike: one training batch at 1.15 nats against a mean of 0.336 before it
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.259 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.179 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.94 | - | 3690 | 0.750 | 0 | 0 |
| 10 | 1.39 | 1.32 | 4130 | 0.736 | 0.147 | 0.00288 |
| 20 | 0.914 | 0.911 | 4310 | 0.724 | 0.360 | 0.00631 |
| 40 | 0.576 | 0.618 | 4370 | 0.727 | 0.750 | 0.0112 |
| 60 | 0.513 | 0.535 | 4340 | 0.731 | 1.11 | 0.0138 |
| 120 | 0.449 | 0.477 | 4440 | 0.719 | 2.52 | 0.0192 |
| 220 | 0.419 | 0.431 | 4560 | 0.710 | 4.23 | 0.0248 |
| 420 | 0.405 | 0.392 | 4880 | 0.684 | 6.50 | 0.0309 |
| 800 | 0.375 | 0.379 | 5190 | 0.654 | 9.67 | 0.0394 |
| 1450 | 0.391 | 0.400 | 5480 | 0.626 | 13.2 | 0.0478 |
| 2700 | 0.307 | 0.320 | 5440 | 0.627 | 16.0 | 0.0540 |
| 5000 | 0.259 | 0.258 | 5110 | 0.653 | 16.5 | 0.0562 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.521 | 0.274 | 0.206 | 0.0709 | 2.03 | 1.69 |
| 1 | 155 | 0.463 | 0.280 | 0.258 | 0.0651 | 2.96 | 2.37 |
| 2 | 152 | 0.503 | 0.286 | 0.211 | 0.0669 | 3.25 | 2.58 |
| 3 | 154 | 0.559 | 0.244 | 0.197 | 0.0543 | 3.35 | 2.72 |
| 4 | 162 | 0.616 | 0.244 | 0.140 | 0.0572 | 3.25 | 2.77 |
| 5 | 165 | 0.622 | 0.240 | 0.138 | 0.0524 | 3.21 | 2.70 |
| 6 | 167 | 0.667 | 0.234 | 0.0987 | 0.0458 | 3.38 | 2.79 |
| 7 | 150 | 0.657 | 0.222 | 0.121 | 0.0360 | 3.34 | 2.81 |
| 8 | 152 | 0.659 | 0.219 | 0.122 | 0.0296 | 3.36 | 2.78 |
| 9 | 151 | 0.650 | 0.201 | 0.150 | 0.0273 | 3.23 | 2.77 |
| 10 | 158 | 0.609 | 0.182 | 0.209 | 0.0299 | 3.16 | 2.80 |
| 11 | 163 | 0.674 | 0.179 | 0.147 | 0.0243 | 3.15 | 2.79 |
| 12 | 175 | 0.669 | 0.174 | 0.157 | 0.0225 | 3.21 | 2.80 |
| 13 | 175 | 0.679 | 0.174 | 0.147 | 0.0190 | 3.21 | 2.83 |
| 14 | 182 | 0.692 | 0.160 | 0.148 | 0.0201 | 3.15 | 2.86 |
| 15 | 178 | 0.659 | 0.149 | 0.193 | 0.0249 | 3.14 | 2.94 |
| 16 | 174 | 0.737 | 0.111 | 0.152 | 0.0304 | 3.07 | 3.05 |
| 17 | 179 | 0.721 | 0.0983 | 0.180 | 0.0200 | 3.21 | 3.10 |
| 18 | 179 | 0.731 | 0.0897 | 0.179 | 0.0203 | 3.25 | 3.18 |
| 19 | 176 | 0.730 | 0.0688 | 0.201 | 0.0248 | 3.15 | 3.33 |
| 20 | 182 | 0.701 | 0.0571 | 0.242 | 0.0178 | 3.06 | 3.34 |
| 21 | 194 | 0.682 | 0.0399 | 0.278 | 0.0143 | 3.02 | 3.33 |
| 22 | 222 | 0.642 | 0.0347 | 0.323 | 0.00848 | 3.07 | 3.27 |
| 23 | 236 | 0.661 | 0.0320 | 0.306 | 0.00784 | 3.17 | 3.23 |
| 24 | 252 | 0.609 | 0.0249 | 0.366 | 0.00654 | 3.16 | 3.24 |
| 25 | 269 | 0.638 | 0.0266 | 0.335 | 0.00634 | 3.18 | 3.31 |
| 26 | 267 | 0.643 | 0.0246 | 0.333 | 0.0122 | 2.99 | 3.37 |
| 27 | 210 | 0.428 | 0.0103 | 0.562 | 0.0252 | 2.34 | 3.26 |

## h. Anomalies

- the mask needs a scale of 1.27 on its selection numbers to keep exactly K
