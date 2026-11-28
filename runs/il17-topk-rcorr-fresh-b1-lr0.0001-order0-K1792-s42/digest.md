# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-order0-K1792-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-order0-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the data order is 0 in place of 42; the seed stays 42
- config diff from the parent:
  - data.order_seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

The paired noise on the second model, from the data order (the seed alone changed nothing on Qwen3-0.6B, where nothing draws random numbers; the same code runs here).

**Predictions**

- within 3% of the reference; on Qwen3-0.6B the data order moved the baseline by 1.4%
- half as many contexts an update as on Qwen3-0.6B, so the noise may be larger

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 25 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.26% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.554 against train_kl_window_mean 0.574 over the last 10% of steps (-3.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.574 | 0.548 [+4.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.551 | 0.510 [+8.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.551 | 0.510 [+8.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 850: spike: one training batch at 2.76 nats against a mean of 0.761 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 2.45 nats against a mean of 0.660 before it
- step 3650: spike: one training batch at 2.37 nats against a mean of 0.628 before it
- step 4900: best validation_kl on the probe batch: 0.541 nats
- step 5000: kept set never stops changing (final rate 0.305 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000124)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.12 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 3.26 | 4.09 | 1790 | 1.00 | 0.263 | 0.00150 |
| 20 | 2.12 | 2.74 | 1790 | 1.00 | 0.660 | 0.00344 |
| 40 | 1.22 | 1.37 | 1790 | 1.00 | 1.38 | 0.00664 |
| 60 | 0.972 | 1.04 | 1790 | 1.00 | 1.93 | 0.00759 |
| 120 | 0.799 | 0.906 | 1790 | 1.00 | 3.91 | 0.00949 |
| 220 | 0.780 | 0.866 | 1790 | 1.00 | 6.65 | 0.0112 |
| 420 | 0.736 | 0.788 | 1790 | 1.00 | 10.6 | 0.0136 |
| 800 | 0.716 | 0.761 | 1790 | 1.00 | 16.1 | 0.0169 |
| 1450 | 0.797 | 0.775 | 1790 | 1.00 | 24.0 | 0.0220 |
| 2700 | 0.633 | 0.636 | 1790 | 1.00 | 29.8 | 0.0250 |
| 5000 | 0.551 | 0.583 | 1790 | 1.00 | 31.6 | 0.0260 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.509 | 0.281 | 0.210 | 0.0788 | 3.03 | 2.93 |
| 1 | 64.0 | 0.452 | 0.252 | 0.296 | 0.0648 | 4.89 | 3.94 |
| 2 | 64.0 | 0.553 | 0.266 | 0.182 | 0.0795 | 5.33 | 4.17 |
| 3 | 64.0 | 0.525 | 0.212 | 0.263 | 0.0839 | 5.47 | 4.36 |
| 4 | 64.0 | 0.634 | 0.211 | 0.154 | 0.0681 | 5.67 | 4.40 |
| 5 | 64.0 | 0.675 | 0.202 | 0.123 | 0.0636 | 5.31 | 4.38 |
| 6 | 64.0 | 0.704 | 0.189 | 0.107 | 0.0558 | 6.04 | 4.52 |
| 7 | 64.0 | 0.690 | 0.188 | 0.122 | 0.0473 | 5.80 | 4.58 |
| 8 | 64.0 | 0.708 | 0.176 | 0.116 | 0.0423 | 5.84 | 4.61 |
| 9 | 64.0 | 0.687 | 0.150 | 0.162 | 0.0444 | 5.76 | 4.69 |
| 10 | 64.0 | 0.615 | 0.120 | 0.265 | 0.0424 | 5.67 | 4.81 |
| 11 | 64.0 | 0.712 | 0.130 | 0.158 | 0.0335 | 5.61 | 4.90 |
| 12 | 64.0 | 0.728 | 0.133 | 0.139 | 0.0324 | 5.67 | 5.02 |
| 13 | 64.0 | 0.729 | 0.130 | 0.142 | 0.0248 | 5.89 | 5.11 |
| 14 | 64.0 | 0.751 | 0.117 | 0.132 | 0.0248 | 5.84 | 5.17 |
| 15 | 64.0 | 0.718 | 0.105 | 0.176 | 0.0275 | 5.77 | 5.44 |
| 16 | 64.0 | 0.778 | 0.0685 | 0.154 | 0.0437 | 6.19 | 5.64 |
| 17 | 64.0 | 0.747 | 0.0539 | 0.199 | 0.0258 | 6.30 | 5.70 |
| 18 | 64.0 | 0.753 | 0.0460 | 0.201 | 0.0258 | 6.25 | 5.88 |
| 19 | 64.0 | 0.762 | 0.0332 | 0.205 | 0.0334 | 6.38 | 6.04 |
| 20 | 64.0 | 0.706 | 0.0265 | 0.268 | 0.0285 | 6.72 | 6.57 |
| 21 | 64.0 | 0.709 | 0.0212 | 0.270 | 0.0258 | 6.78 | 6.71 |
| 22 | 64.0 | 0.670 | 0.0185 | 0.312 | 0.0226 | 6.98 | 7.02 |
| 23 | 64.0 | 0.666 | 0.0177 | 0.317 | 0.0201 | 7.14 | 7.03 |
| 24 | 64.0 | 0.574 | 0.0133 | 0.413 | 0.0240 | 6.88 | 7.09 |
| 25 | 64.0 | 0.575 | 0.0120 | 0.413 | 0.0321 | 7.03 | 7.21 |
| 26 | 64.0 | 0.428 | 0.0103 | 0.562 | 0.0569 | 6.48 | 7.27 |
| 27 | 64.0 | 0.456 | 0.00389 | 0.540 | 0.137 | 4.76 | 6.94 |

## h. Anomalies

- none flagged
