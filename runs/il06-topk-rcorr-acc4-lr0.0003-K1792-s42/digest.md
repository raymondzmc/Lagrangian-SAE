# Digest: il06-topk-rcorr-acc4-lr0.0003-K1792-s42

## a. Header

- run: il06-topk-rcorr-acc4-lr0.0003-K1792-s42
- parent: il06-topk-rcorr-lr0.0003-K1792-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 1250 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 32 contexts an update (four batches of 8 accumulated) and 1,250 updates in place of 8 contexts and 5,000: the same 40,000 contexts read, the warm-up over the same 800
- config diff from the parent:
  - optim.accumulate: 1 -> 4
  - optim.warmup_steps: 100 -> 25

## b. Hypothesis and predictions

**Hypothesis**

Set-up check B3: does a larger batch, at the same text read, train the correction better? The gradient is noisier at 8 contexts; with a quarter of the updates the larger batch has to make each one count four times.

**Predictions**

- with Adam, four times fewer updates at the same rate move the weights less: at the same rate this run is expected to be worse than 8 contexts an update, and its best rate to be the highest of the three
- compared at matched contexts read along the curve, not only at the end
- if the best of these three is within 3% of the best at 8 contexts, the levels are equal by KL and the cheaper one is kept

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 64 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.47% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.442 against train_kl_window_mean 0.451 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.449 | 0.435 [+3.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.441 | 0.429 [+2.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.441 | 0.429 [+2.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 1250 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 550: output_share_from_bypass at 90% of its final value
- step 600: re-mixing matrix at 90% of its final change
- step 650: bypass matrix at 90% of its final norm
- step 1250: best validation_kl on the probe batch: 0.441 nats
- step 1250: kept set never stops changing (final rate 0.240 per 100 steps)
- step 1250: correction never stops changing (final ratio 0.000216)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.15 | 1.73 | 1790 | 1.00 | 1.38 | 0.0202 |
| 20 | 0.944 | 1.07 | 1790 | 1.00 | 3.04 | 0.0283 |
| 30 | 0.833 | 0.908 | 1790 | 1.00 | 4.43 | 0.0332 |
| 40 | 0.777 | 0.831 | 1790 | 1.00 | 5.31 | 0.0354 |
| 70 | 0.708 | 0.732 | 1790 | 1.00 | 7.00 | 0.0385 |
| 110 | 0.650 | 0.673 | 1790 | 1.00 | 8.81 | 0.0419 |
| 180 | 0.640 | 0.652 | 1790 | 1.00 | 12.0 | 0.0488 |
| 290 | 0.620 | 0.640 | 1790 | 1.00 | 15.1 | 0.0562 |
| 480 | 0.573 | 0.570 | 1790 | 1.00 | 19.3 | 0.0647 |
| 750 | 0.493 | 0.515 | 1790 | 1.00 | 21.7 | 0.0709 |
| 1250 | 0.441 | 0.451 | 1790 | 1.00 | 22.9 | 0.0740 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.447 | 0.361 | 0.192 | 0.107 | 2.86 | 2.42 |
| 1 | 64.0 | 0.426 | 0.324 | 0.249 | 0.104 | 3.41 | 2.71 |
| 2 | 64.0 | 0.456 | 0.339 | 0.204 | 0.108 | 3.77 | 3.11 |
| 3 | 64.0 | 0.525 | 0.277 | 0.199 | 0.0898 | 4.40 | 3.26 |
| 4 | 64.0 | 0.594 | 0.261 | 0.145 | 0.0782 | 4.16 | 3.23 |
| 5 | 64.0 | 0.594 | 0.263 | 0.143 | 0.0684 | 3.97 | 3.10 |
| 6 | 64.0 | 0.641 | 0.259 | 0.0998 | 0.0644 | 4.49 | 3.27 |
| 7 | 64.0 | 0.634 | 0.245 | 0.121 | 0.0455 | 4.27 | 3.29 |
| 8 | 64.0 | 0.632 | 0.243 | 0.125 | 0.0411 | 4.41 | 3.25 |
| 9 | 64.0 | 0.622 | 0.222 | 0.156 | 0.0398 | 4.10 | 3.22 |
| 10 | 64.0 | 0.568 | 0.210 | 0.222 | 0.0360 | 3.87 | 3.34 |
| 11 | 64.0 | 0.624 | 0.219 | 0.156 | 0.0331 | 3.95 | 3.39 |
| 12 | 64.0 | 0.620 | 0.211 | 0.169 | 0.0290 | 3.92 | 3.42 |
| 13 | 64.0 | 0.626 | 0.213 | 0.162 | 0.0269 | 3.97 | 3.51 |
| 14 | 64.0 | 0.640 | 0.200 | 0.159 | 0.0280 | 3.95 | 3.54 |
| 15 | 64.0 | 0.602 | 0.187 | 0.211 | 0.0334 | 4.03 | 3.77 |
| 16 | 64.0 | 0.675 | 0.148 | 0.178 | 0.0443 | 4.13 | 4.02 |
| 17 | 64.0 | 0.691 | 0.118 | 0.191 | 0.0315 | 4.46 | 4.14 |
| 18 | 64.0 | 0.687 | 0.115 | 0.198 | 0.0336 | 4.55 | 4.40 |
| 19 | 64.0 | 0.679 | 0.0935 | 0.228 | 0.0442 | 4.51 | 4.71 |
| 20 | 64.0 | 0.647 | 0.0787 | 0.274 | 0.0364 | 4.71 | 4.89 |
| 21 | 64.0 | 0.632 | 0.0587 | 0.309 | 0.0325 | 4.76 | 5.15 |
| 22 | 64.0 | 0.596 | 0.0527 | 0.351 | 0.0262 | 5.06 | 5.21 |
| 23 | 64.0 | 0.619 | 0.0505 | 0.330 | 0.0245 | 5.24 | 5.31 |
| 24 | 64.0 | 0.562 | 0.0416 | 0.396 | 0.0268 | 5.21 | 5.48 |
| 25 | 64.0 | 0.576 | 0.0434 | 0.380 | 0.0324 | 5.36 | 5.72 |
| 26 | 64.0 | 0.578 | 0.0389 | 0.383 | 0.0466 | 5.00 | 5.87 |
| 27 | 64.0 | 0.467 | 0.0149 | 0.518 | 0.0545 | 3.35 | 5.35 |

## h. Anomalies

- none flagged
