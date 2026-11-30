# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s0

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K1792-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.91% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.426 against train_kl_window_mean 0.435 over the last 10% of steps (-2.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.434 | 0.434 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.424 | 0.424 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.424 | 0.424 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1700: spike: one training batch at 1.42 nats against a mean of 0.597 before it
- step 1800: spike: one training batch at 1.40 nats against a mean of 0.583 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2700: spike: one training batch at 1.38 nats against a mean of 0.552 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.424 nats
- step 5000: kept set never stops changing (final rate 0.226 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.94 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.39 | 2.30 | 1790 | 1.00 | 0.159 | 0.00363 |
| 20 | 1.73 | 1.88 | 1790 | 1.00 | 0.401 | 0.00813 |
| 40 | 1.07 | 1.20 | 1790 | 1.00 | 0.852 | 0.0155 |
| 60 | 0.932 | 1.00 | 1790 | 1.00 | 1.21 | 0.0190 |
| 120 | 0.768 | 0.802 | 1790 | 1.00 | 2.42 | 0.0237 |
| 220 | 0.699 | 0.696 | 1790 | 1.00 | 3.98 | 0.0293 |
| 420 | 0.683 | 0.667 | 1790 | 1.00 | 6.59 | 0.0372 |
| 800 | 0.595 | 0.585 | 1790 | 1.00 | 9.47 | 0.0451 |
| 1450 | 0.538 | 0.570 | 1790 | 1.00 | 12.9 | 0.0538 |
| 2700 | 0.515 | 0.551 | 1790 | 1.00 | 17.0 | 0.0649 |
| 5000 | 0.424 | 0.421 | 1790 | 1.00 | 18.0 | 0.0684 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.499 | 0.288 | 0.213 | 0.0882 | 1.89 | 1.57 |
| 1 | 64.0 | 0.448 | 0.268 | 0.284 | 0.0899 | 2.33 | 1.98 |
| 2 | 64.0 | 0.465 | 0.307 | 0.227 | 0.0959 | 3.05 | 2.54 |
| 3 | 64.0 | 0.530 | 0.259 | 0.211 | 0.0808 | 3.22 | 2.70 |
| 4 | 64.0 | 0.594 | 0.256 | 0.150 | 0.0703 | 3.25 | 2.65 |
| 5 | 64.0 | 0.595 | 0.255 | 0.151 | 0.0624 | 3.18 | 2.59 |
| 6 | 64.0 | 0.647 | 0.246 | 0.107 | 0.0562 | 3.32 | 2.66 |
| 7 | 64.0 | 0.639 | 0.231 | 0.130 | 0.0413 | 3.31 | 2.69 |
| 8 | 64.0 | 0.638 | 0.231 | 0.131 | 0.0377 | 3.34 | 2.69 |
| 9 | 64.0 | 0.620 | 0.216 | 0.164 | 0.0307 | 3.17 | 2.73 |
| 10 | 64.0 | 0.569 | 0.199 | 0.232 | 0.0346 | 3.12 | 2.79 |
| 11 | 64.0 | 0.625 | 0.208 | 0.167 | 0.0288 | 3.11 | 2.82 |
| 12 | 64.0 | 0.621 | 0.203 | 0.176 | 0.0261 | 3.16 | 2.88 |
| 13 | 64.0 | 0.632 | 0.202 | 0.166 | 0.0230 | 3.20 | 2.96 |
| 14 | 64.0 | 0.639 | 0.194 | 0.168 | 0.0242 | 3.21 | 3.00 |
| 15 | 64.0 | 0.603 | 0.179 | 0.219 | 0.0296 | 3.21 | 3.15 |
| 16 | 64.0 | 0.678 | 0.141 | 0.181 | 0.0406 | 3.30 | 3.32 |
| 17 | 64.0 | 0.690 | 0.112 | 0.198 | 0.0286 | 3.60 | 3.36 |
| 18 | 64.0 | 0.686 | 0.109 | 0.205 | 0.0313 | 3.61 | 3.58 |
| 19 | 64.0 | 0.679 | 0.0874 | 0.234 | 0.0419 | 3.59 | 3.80 |
| 20 | 64.0 | 0.646 | 0.0747 | 0.279 | 0.0341 | 3.77 | 3.95 |
| 21 | 64.0 | 0.631 | 0.0555 | 0.313 | 0.0306 | 3.84 | 4.10 |
| 22 | 64.0 | 0.593 | 0.0492 | 0.357 | 0.0245 | 4.00 | 4.13 |
| 23 | 64.0 | 0.616 | 0.0470 | 0.337 | 0.0227 | 4.17 | 4.18 |
| 24 | 64.0 | 0.561 | 0.0378 | 0.401 | 0.0242 | 4.16 | 4.29 |
| 25 | 64.0 | 0.571 | 0.0398 | 0.389 | 0.0323 | 4.24 | 4.49 |
| 26 | 64.0 | 0.575 | 0.0363 | 0.389 | 0.0446 | 4.04 | 4.68 |
| 27 | 64.0 | 0.434 | 0.0140 | 0.552 | 0.0528 | 2.94 | 4.47 |

## h. Anomalies

- none flagged
