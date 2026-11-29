# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 128 a layer, seed 42.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 3567 against K 3584, -0.5%)
- NaN or spike: yes (0 non-finite values, 21 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.408 against train_kl_window_mean 0.425 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.418 | 0.405 [+3.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.394 | 0.380 [+3.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.395 | 0.380 [+3.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3567 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1700: spike: one training batch at 2.19 nats against a mean of 0.546 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3150: spike: one training batch at 1.82 nats against a mean of 0.471 before it
- step 3200: spike: one training batch at 2.07 nats against a mean of 0.513 before it
- step 5000: best validation_kl on the probe batch: 0.395 nats
- step 5000: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.245 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000123)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 1.47 | 2.29 | 4300 | 0.699 | 0.267 | 0.00139 |
| 20 | 1.05 | 1.27 | 3970 | 0.723 | 0.624 | 0.00282 |
| 40 | 0.713 | 0.808 | 3700 | 0.742 | 1.26 | 0.00512 |
| 60 | 0.676 | 0.790 | 3530 | 0.751 | 1.91 | 0.00637 |
| 120 | 0.554 | 0.572 | 3520 | 0.745 | 4.07 | 0.00805 |
| 220 | 0.498 | 0.561 | 3580 | 0.747 | 6.92 | 0.00978 |
| 420 | 0.509 | 0.541 | 3490 | 0.752 | 10.8 | 0.0122 |
| 800 | 0.510 | 0.553 | 3590 | 0.760 | 16.4 | 0.0153 |
| 1450 | 0.494 | 0.544 | 3560 | 0.760 | 22.7 | 0.0189 |
| 2700 | 0.494 | 0.530 | 3550 | 0.766 | 30.1 | 0.0235 |
| 5000 | 0.395 | 0.419 | 3570 | 0.751 | 31.4 | 0.0235 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 122 | 0.519 | 0.278 | 0.204 | 0.0621 | 3.66 | 3.43 |
| 1 | 135 | 0.476 | 0.231 | 0.292 | 0.0581 | 4.93 | 3.93 |
| 2 | 135 | 0.586 | 0.238 | 0.176 | 0.0628 | 5.47 | 4.05 |
| 3 | 140 | 0.542 | 0.194 | 0.265 | 0.0611 | 5.22 | 4.23 |
| 4 | 141 | 0.645 | 0.199 | 0.155 | 0.0590 | 5.55 | 4.26 |
| 5 | 133 | 0.691 | 0.187 | 0.123 | 0.0548 | 5.24 | 4.29 |
| 6 | 131 | 0.718 | 0.179 | 0.103 | 0.0552 | 5.86 | 4.51 |
| 7 | 127 | 0.700 | 0.179 | 0.121 | 0.0472 | 5.83 | 4.64 |
| 8 | 127 | 0.719 | 0.168 | 0.113 | 0.0404 | 6.06 | 4.68 |
| 9 | 126 | 0.695 | 0.147 | 0.159 | 0.0439 | 5.95 | 4.82 |
| 10 | 123 | 0.634 | 0.114 | 0.252 | 0.0426 | 5.83 | 4.90 |
| 11 | 120 | 0.728 | 0.124 | 0.148 | 0.0379 | 5.76 | 5.01 |
| 12 | 119 | 0.746 | 0.124 | 0.131 | 0.0358 | 5.82 | 5.14 |
| 13 | 120 | 0.748 | 0.121 | 0.131 | 0.0281 | 5.97 | 5.22 |
| 14 | 124 | 0.772 | 0.108 | 0.121 | 0.0260 | 5.82 | 5.28 |
| 15 | 123 | 0.742 | 0.0964 | 0.162 | 0.0278 | 5.83 | 5.51 |
| 16 | 125 | 0.802 | 0.0607 | 0.137 | 0.0443 | 6.03 | 5.65 |
| 17 | 120 | 0.762 | 0.0488 | 0.189 | 0.0266 | 6.13 | 5.65 |
| 18 | 122 | 0.774 | 0.0400 | 0.186 | 0.0235 | 6.06 | 5.71 |
| 19 | 126 | 0.785 | 0.0280 | 0.187 | 0.0289 | 6.00 | 5.77 |
| 20 | 123 | 0.730 | 0.0225 | 0.247 | 0.0209 | 6.41 | 6.34 |
| 21 | 126 | 0.732 | 0.0178 | 0.250 | 0.0169 | 6.61 | 6.46 |
| 22 | 127 | 0.694 | 0.0154 | 0.291 | 0.0136 | 6.72 | 6.68 |
| 23 | 126 | 0.689 | 0.0149 | 0.296 | 0.0102 | 6.92 | 6.70 |
| 24 | 128 | 0.606 | 0.0111 | 0.383 | 0.0125 | 6.81 | 6.74 |
| 25 | 130 | 0.602 | 0.0104 | 0.388 | 0.0156 | 6.88 | 6.85 |
| 26 | 132 | 0.457 | 0.00903 | 0.534 | 0.0348 | 6.49 | 6.85 |
| 27 | 135 | 0.439 | 0.00433 | 0.557 | 0.104 | 4.99 | 6.57 |

## h. Anomalies

- none flagged
