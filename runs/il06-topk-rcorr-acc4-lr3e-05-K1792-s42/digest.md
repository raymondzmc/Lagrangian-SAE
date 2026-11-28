# Digest: il06-topk-rcorr-acc4-lr3e-05-K1792-s42

## a. Header

- run: il06-topk-rcorr-acc4-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-lr3e-05-K1792-s42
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
- still improving at the end: no (validation_kl changes by +0.80% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.530 against train_kl_window_mean 0.542 over the last 10% of steps (-2.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.541 | 0.435 [+24.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.531 | 0.429 [+24.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.531 | 0.429 [+24.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 1250 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 550: output_share_from_bypass at 90% of its final value
- step 750: re-mixing matrix at 90% of its final change
- step 750: bypass matrix at 90% of its final norm
- step 850: correction_update_to_weight_ratio under 1e-4 from here on
- step 1150: best validation_kl on the probe batch: 0.527 nats
- step 1250: kept set never stops changing (final rate 0.230 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.16 | 2.20 | 1790 | 1.00 | 0.218 | 0.00475 |
| 20 | 1.29 | 1.53 | 1790 | 1.00 | 0.549 | 0.0114 |
| 30 | 1.02 | 1.14 | 1790 | 1.00 | 0.839 | 0.0157 |
| 40 | 0.933 | 0.997 | 1790 | 1.00 | 1.01 | 0.0174 |
| 70 | 0.816 | 0.857 | 1790 | 1.00 | 1.29 | 0.0192 |
| 110 | 0.745 | 0.774 | 1790 | 1.00 | 1.58 | 0.0210 |
| 180 | 0.680 | 0.713 | 1790 | 1.00 | 2.02 | 0.0233 |
| 290 | 0.635 | 0.660 | 1790 | 1.00 | 2.60 | 0.0261 |
| 480 | 0.583 | 0.608 | 1790 | 1.00 | 3.34 | 0.0292 |
| 750 | 0.546 | 0.564 | 1790 | 1.00 | 3.96 | 0.0319 |
| 1250 | 0.531 | 0.544 | 1790 | 1.00 | 4.32 | 0.0336 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.608 | 0.126 | 0.266 | 0.0779 | 0.360 | 0.320 |
| 1 | 64.0 | 0.490 | 0.130 | 0.379 | 0.0618 | 0.450 | 0.473 |
| 2 | 64.0 | 0.538 | 0.152 | 0.310 | 0.0710 | 0.553 | 0.596 |
| 3 | 64.0 | 0.578 | 0.121 | 0.300 | 0.0658 | 0.629 | 0.620 |
| 4 | 64.0 | 0.650 | 0.130 | 0.220 | 0.0579 | 0.708 | 0.614 |
| 5 | 64.0 | 0.669 | 0.131 | 0.200 | 0.0522 | 0.651 | 0.602 |
| 6 | 64.0 | 0.729 | 0.127 | 0.144 | 0.0506 | 0.697 | 0.624 |
| 7 | 64.0 | 0.710 | 0.119 | 0.171 | 0.0368 | 0.657 | 0.638 |
| 8 | 64.0 | 0.705 | 0.121 | 0.175 | 0.0298 | 0.677 | 0.642 |
| 9 | 64.0 | 0.669 | 0.115 | 0.216 | 0.0276 | 0.645 | 0.657 |
| 10 | 64.0 | 0.596 | 0.108 | 0.296 | 0.0284 | 0.645 | 0.700 |
| 11 | 64.0 | 0.671 | 0.114 | 0.215 | 0.0254 | 0.628 | 0.704 |
| 12 | 64.0 | 0.660 | 0.114 | 0.226 | 0.0236 | 0.632 | 0.717 |
| 13 | 64.0 | 0.665 | 0.118 | 0.217 | 0.0199 | 0.656 | 0.743 |
| 14 | 64.0 | 0.666 | 0.118 | 0.216 | 0.0205 | 0.683 | 0.764 |
| 15 | 64.0 | 0.623 | 0.111 | 0.266 | 0.0233 | 0.747 | 0.818 |
| 16 | 64.0 | 0.714 | 0.0801 | 0.206 | 0.0378 | 0.843 | 0.885 |
| 17 | 64.0 | 0.687 | 0.0660 | 0.247 | 0.0232 | 0.979 | 0.911 |
| 18 | 64.0 | 0.685 | 0.0643 | 0.250 | 0.0263 | 0.972 | 1.00 |
| 19 | 64.0 | 0.667 | 0.0471 | 0.286 | 0.0392 | 0.950 | 1.06 |
| 20 | 64.0 | 0.618 | 0.0372 | 0.344 | 0.0306 | 1.04 | 1.11 |
| 21 | 64.0 | 0.583 | 0.0269 | 0.390 | 0.0262 | 1.07 | 1.17 |
| 22 | 64.0 | 0.542 | 0.0231 | 0.435 | 0.0205 | 1.12 | 1.21 |
| 23 | 64.0 | 0.571 | 0.0215 | 0.407 | 0.0192 | 1.14 | 1.21 |
| 24 | 64.0 | 0.508 | 0.0165 | 0.475 | 0.0207 | 1.07 | 1.23 |
| 25 | 64.0 | 0.538 | 0.0162 | 0.446 | 0.0287 | 1.09 | 1.26 |
| 26 | 64.0 | 0.542 | 0.0136 | 0.444 | 0.0418 | 1.06 | 1.27 |
| 27 | 64.0 | 0.339 | 0.00455 | 0.656 | 0.0380 | 0.722 | 1.16 |

## h. Anomalies

- none flagged
