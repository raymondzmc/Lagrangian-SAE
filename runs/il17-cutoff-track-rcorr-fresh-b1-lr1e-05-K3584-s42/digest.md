# Digest: il17-cutoff-track-rcorr-fresh-b1-lr1e-05-K3584-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr1e-05-K3584-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr1e-05-K3584-s42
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

- reached the count: no (active_count 3547 against K 3584, -1.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.23% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.386 against train_kl_window_mean 0.406 over the last 10% of steps (-5.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.406 | 0.405 [+0.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.380 | 0.380 [-0.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.391 | 0.380 [+2.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3547 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 10: correction_update_to_weight_ratio under 1e-4 from here on
- step 2050: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.914 nats against a mean of 0.452 before it
- step 2600: re-mixing matrix at 90% of its final change
- step 2800: bypass matrix at 90% of its final norm
- step 4700: best validation_kl on the probe batch: 0.381 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.259 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 2.49 | 2.73 | 3520 | 0.737 | 0.0304 | 0.000199 |
| 20 | 2.00 | 2.31 | 3630 | 0.729 | 0.101 | 0.000686 |
| 40 | 1.47 | 1.62 | 3740 | 0.717 | 0.274 | 0.00164 |
| 60 | 1.06 | 1.25 | 3530 | 0.724 | 0.428 | 0.00244 |
| 120 | 0.744 | 0.780 | 3500 | 0.728 | 0.777 | 0.00403 |
| 220 | 0.613 | 0.770 | 3520 | 0.733 | 1.11 | 0.00507 |
| 420 | 0.542 | 0.622 | 3510 | 0.738 | 1.55 | 0.00610 |
| 800 | 0.495 | 0.520 | 3510 | 0.738 | 2.18 | 0.00719 |
| 1450 | 0.449 | 0.489 | 3520 | 0.739 | 2.97 | 0.00827 |
| 2700 | 0.402 | 0.429 | 3510 | 0.737 | 3.84 | 0.00923 |
| 5000 | 0.391 | 0.403 | 3550 | 0.733 | 4.22 | 0.00975 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 122 | 0.648 | 0.0936 | 0.259 | 0.0486 | 0.383 | 0.355 |
| 1 | 131 | 0.489 | 0.0929 | 0.418 | 0.0353 | 0.548 | 0.505 |
| 2 | 132 | 0.639 | 0.0941 | 0.267 | 0.0401 | 0.606 | 0.525 |
| 3 | 136 | 0.547 | 0.0756 | 0.378 | 0.0478 | 0.583 | 0.563 |
| 4 | 137 | 0.677 | 0.0866 | 0.236 | 0.0474 | 0.675 | 0.564 |
| 5 | 131 | 0.738 | 0.0840 | 0.178 | 0.0512 | 0.646 | 0.574 |
| 6 | 127 | 0.770 | 0.0822 | 0.148 | 0.0494 | 0.702 | 0.609 |
| 7 | 124 | 0.749 | 0.0848 | 0.166 | 0.0419 | 0.694 | 0.637 |
| 8 | 125 | 0.769 | 0.0784 | 0.152 | 0.0364 | 0.726 | 0.658 |
| 9 | 122 | 0.722 | 0.0702 | 0.208 | 0.0341 | 0.729 | 0.690 |
| 10 | 122 | 0.621 | 0.0546 | 0.324 | 0.0349 | 0.751 | 0.716 |
| 11 | 119 | 0.746 | 0.0607 | 0.193 | 0.0288 | 0.710 | 0.723 |
| 12 | 117 | 0.763 | 0.0668 | 0.170 | 0.0273 | 0.733 | 0.751 |
| 13 | 121 | 0.766 | 0.0645 | 0.170 | 0.0203 | 0.752 | 0.767 |
| 14 | 125 | 0.790 | 0.0579 | 0.152 | 0.0189 | 0.740 | 0.784 |
| 15 | 124 | 0.744 | 0.0554 | 0.201 | 0.0199 | 0.810 | 0.857 |
| 16 | 127 | 0.816 | 0.0320 | 0.152 | 0.0317 | 0.948 | 0.895 |
| 17 | 121 | 0.745 | 0.0236 | 0.231 | 0.0171 | 0.983 | 0.875 |
| 18 | 123 | 0.751 | 0.0205 | 0.229 | 0.0165 | 0.957 | 0.904 |
| 19 | 125 | 0.756 | 0.0136 | 0.231 | 0.0191 | 0.956 | 0.911 |
| 20 | 123 | 0.692 | 0.0101 | 0.298 | 0.0128 | 0.973 | 0.964 |
| 21 | 126 | 0.691 | 0.00760 | 0.301 | 0.00989 | 0.960 | 0.971 |
| 22 | 128 | 0.650 | 0.00610 | 0.343 | 0.00685 | 0.961 | 0.994 |
| 23 | 128 | 0.657 | 0.00531 | 0.338 | 0.00491 | 0.980 | 0.977 |
| 24 | 128 | 0.572 | 0.00389 | 0.424 | 0.00674 | 0.939 | 0.975 |
| 25 | 131 | 0.582 | 0.00307 | 0.415 | 0.00836 | 0.933 | 0.988 |
| 26 | 133 | 0.470 | 0.00209 | 0.527 | 0.0140 | 0.877 | 1.00 |
| 27 | 139 | 0.372 | 0.000679 | 0.627 | 0.0140 | 0.627 | 0.977 |

## h. Anomalies

- none flagged
