# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr3e-05-K3584-s42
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

- reached the count: yes (active_count 3554 against K 3584, -0.8%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.88% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.354 against train_kl_window_mean 0.372 over the last 10% of steps (-4.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.368 | 0.405 [-9.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.349 | 0.380 [-8.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.341 | 0.380 [-10.3%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3554 | 3584 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2000: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.889 nats against a mean of 0.428 before it
- step 2400: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 3000: spike: one training batch at 0.863 nats against a mean of 0.417 before it
- step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.341 nats
- step 5000: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.256 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | 0.735 | 0 | 0 |
| 10 | 2.06 | 2.59 | 3740 | 0.731 | 0.0900 | 0.000566 |
| 20 | 1.50 | 1.85 | 4020 | 0.711 | 0.260 | 0.00151 |
| 40 | 0.965 | 1.18 | 3610 | 0.725 | 0.564 | 0.00298 |
| 60 | 0.757 | 0.940 | 3550 | 0.732 | 0.845 | 0.00415 |
| 120 | 0.619 | 0.635 | 3430 | 0.734 | 1.60 | 0.00586 |
| 220 | 0.522 | 0.601 | 3590 | 0.741 | 2.48 | 0.00696 |
| 420 | 0.513 | 0.554 | 3530 | 0.743 | 3.75 | 0.00834 |
| 800 | 0.457 | 0.478 | 3530 | 0.741 | 5.53 | 0.00982 |
| 1450 | 0.430 | 0.444 | 3500 | 0.741 | 7.67 | 0.0113 |
| 2700 | 0.381 | 0.404 | 3520 | 0.741 | 9.79 | 0.0128 |
| 5000 | 0.341 | 0.369 | 3550 | 0.735 | 10.5 | 0.0135 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 122 | 0.629 | 0.122 | 0.249 | 0.0417 | 0.796 | 0.742 |
| 1 | 131 | 0.480 | 0.131 | 0.389 | 0.0349 | 1.25 | 1.20 |
| 2 | 131 | 0.610 | 0.144 | 0.246 | 0.0407 | 1.74 | 1.44 |
| 3 | 137 | 0.535 | 0.111 | 0.354 | 0.0496 | 1.68 | 1.52 |
| 4 | 138 | 0.659 | 0.124 | 0.217 | 0.0443 | 1.83 | 1.51 |
| 5 | 131 | 0.719 | 0.117 | 0.163 | 0.0489 | 1.75 | 1.51 |
| 6 | 128 | 0.750 | 0.114 | 0.136 | 0.0476 | 1.90 | 1.57 |
| 7 | 124 | 0.731 | 0.115 | 0.153 | 0.0412 | 1.86 | 1.62 |
| 8 | 126 | 0.755 | 0.106 | 0.139 | 0.0349 | 1.95 | 1.64 |
| 9 | 123 | 0.713 | 0.0938 | 0.193 | 0.0352 | 1.86 | 1.68 |
| 10 | 122 | 0.625 | 0.0716 | 0.303 | 0.0355 | 1.90 | 1.72 |
| 11 | 119 | 0.739 | 0.0802 | 0.180 | 0.0303 | 1.88 | 1.74 |
| 12 | 119 | 0.758 | 0.0838 | 0.158 | 0.0293 | 1.90 | 1.79 |
| 13 | 122 | 0.761 | 0.0810 | 0.158 | 0.0223 | 1.95 | 1.81 |
| 14 | 126 | 0.785 | 0.0728 | 0.143 | 0.0199 | 1.88 | 1.84 |
| 15 | 125 | 0.741 | 0.0687 | 0.190 | 0.0212 | 1.95 | 1.94 |
| 16 | 127 | 0.809 | 0.0413 | 0.150 | 0.0332 | 2.12 | 2.03 |
| 17 | 121 | 0.748 | 0.0310 | 0.221 | 0.0180 | 2.21 | 2.03 |
| 18 | 122 | 0.754 | 0.0269 | 0.219 | 0.0176 | 2.18 | 2.09 |
| 19 | 126 | 0.763 | 0.0183 | 0.219 | 0.0202 | 2.19 | 2.13 |
| 20 | 123 | 0.702 | 0.0139 | 0.284 | 0.0138 | 2.27 | 2.28 |
| 21 | 126 | 0.703 | 0.0108 | 0.286 | 0.0112 | 2.31 | 2.32 |
| 22 | 127 | 0.665 | 0.00881 | 0.326 | 0.00758 | 2.33 | 2.37 |
| 23 | 127 | 0.672 | 0.00808 | 0.320 | 0.00583 | 2.39 | 2.35 |
| 24 | 128 | 0.591 | 0.00584 | 0.403 | 0.00762 | 2.32 | 2.36 |
| 25 | 131 | 0.599 | 0.00489 | 0.397 | 0.00951 | 2.33 | 2.39 |
| 26 | 134 | 0.481 | 0.00358 | 0.516 | 0.0162 | 2.19 | 2.39 |
| 27 | 138 | 0.408 | 0.00115 | 0.591 | 0.0180 | 1.55 | 2.28 |

## h. Anomalies

- none flagged
