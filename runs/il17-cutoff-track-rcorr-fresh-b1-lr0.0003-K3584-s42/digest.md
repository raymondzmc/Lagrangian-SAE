# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0003-K3584-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr0.0003-K3584-s42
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

- reached the count: no (active_count 3533 against K 3584, -1.4%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.74% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.558 against train_kl_window_mean 0.598 over the last 10% of steps (-6.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.589 | 0.405 [+45.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.561 | 0.380 [+47.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.557 | 0.380 [+46.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3533 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 2.97 nats against a mean of 0.926 before it
- step 1350: output_share_from_bypass at 90% of its final value
- step 2100: bypass matrix at 90% of its final norm
- step 2150: re-mixing matrix at 90% of its final change
- step 3500: spike: one training batch at 2.69 nats against a mean of 0.691 before it
- step 4200: spike: one training batch at 2.31 nats against a mean of 0.646 before it
- step 4950: best validation_kl on the probe batch: 0.549 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.263 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000329)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 1.22 | 1.90 | 4470 | 0.691 | 0.676 | 0.00268 |
| 20 | 0.864 | 1.00 | 4080 | 0.732 | 1.55 | 0.00560 |
| 40 | 0.653 | 0.727 | 3690 | 0.761 | 3.06 | 0.00784 |
| 60 | 0.643 | 0.743 | 3590 | 0.761 | 4.82 | 0.00941 |
| 120 | 0.705 | 0.711 | 3570 | 0.769 | 12.1 | 0.0138 |
| 220 | 0.837 | 0.893 | 3670 | 0.775 | 21.0 | 0.0194 |
| 420 | 0.888 | 0.937 | 3590 | 0.777 | 34.0 | 0.0265 |
| 800 | 0.972 | 0.926 | 3530 | 0.775 | 49.4 | 0.0359 |
| 1450 | 0.859 | 0.907 | 3610 | 0.769 | 63.7 | 0.0407 |
| 2700 | 0.770 | 0.800 | 3480 | 0.769 | 80.1 | 0.0446 |
| 5000 | 0.557 | 0.579 | 3530 | 0.752 | 83.7 | 0.0438 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 122 | 0.361 | 0.492 | 0.147 | 0.208 | 12.5 | 11.1 |
| 1 | 132 | 0.419 | 0.406 | 0.176 | 0.111 | 13.4 | 9.48 |
| 2 | 134 | 0.564 | 0.330 | 0.105 | 0.140 | 13.9 | 9.37 |
| 3 | 140 | 0.503 | 0.312 | 0.185 | 0.110 | 13.3 | 9.47 |
| 4 | 140 | 0.590 | 0.298 | 0.113 | 0.113 | 14.1 | 9.69 |
| 5 | 130 | 0.623 | 0.283 | 0.0940 | 0.0879 | 13.7 | 9.82 |
| 6 | 130 | 0.645 | 0.269 | 0.0855 | 0.101 | 14.9 | 10.2 |
| 7 | 125 | 0.626 | 0.273 | 0.101 | 0.0860 | 14.9 | 10.6 |
| 8 | 125 | 0.644 | 0.256 | 0.100 | 0.0816 | 15.4 | 10.8 |
| 9 | 121 | 0.622 | 0.231 | 0.147 | 0.0929 | 14.8 | 11.3 |
| 10 | 121 | 0.591 | 0.189 | 0.220 | 0.134 | 14.9 | 11.7 |
| 11 | 118 | 0.667 | 0.204 | 0.129 | 0.0621 | 15.0 | 12.2 |
| 12 | 116 | 0.676 | 0.203 | 0.121 | 0.0585 | 15.7 | 12.7 |
| 13 | 117 | 0.679 | 0.201 | 0.121 | 0.0567 | 16.0 | 13.0 |
| 14 | 121 | 0.703 | 0.183 | 0.114 | 0.0417 | 15.4 | 13.4 |
| 15 | 121 | 0.689 | 0.156 | 0.155 | 0.0499 | 15.5 | 14.0 |
| 16 | 126 | 0.747 | 0.105 | 0.147 | 0.0753 | 16.1 | 14.6 |
| 17 | 119 | 0.743 | 0.0881 | 0.169 | 0.0467 | 16.3 | 14.9 |
| 18 | 122 | 0.759 | 0.0752 | 0.165 | 0.0413 | 16.4 | 15.3 |
| 19 | 125 | 0.773 | 0.0536 | 0.173 | 0.0537 | 16.3 | 15.6 |
| 20 | 124 | 0.722 | 0.0454 | 0.232 | 0.0480 | 17.5 | 17.5 |
| 21 | 127 | 0.712 | 0.0367 | 0.251 | 0.0461 | 18.0 | 17.9 |
| 22 | 127 | 0.668 | 0.0341 | 0.298 | 0.0415 | 18.4 | 18.6 |
| 23 | 125 | 0.629 | 0.0356 | 0.335 | 0.0346 | 18.8 | 18.8 |
| 24 | 128 | 0.539 | 0.0256 | 0.436 | 0.0417 | 18.3 | 19.0 |
| 25 | 131 | 0.535 | 0.0244 | 0.441 | 0.0409 | 18.6 | 19.3 |
| 26 | 133 | 0.381 | 0.0199 | 0.599 | 0.232 | 17.6 | 19.4 |
| 27 | 135 | 0.388 | 0.0116 | 0.600 | 0.749 | 14.4 | 18.8 |

## h. Anomalies

- layer 27 alone costs 0.749 nats, 9.94 times the median layer
