# Digest: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: yes (active_count 3563 against K 3584, -0.6%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.299 against train_kl_window_mean 0.305 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.305 | 0.334 [-8.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.297 | 0.318 [-6.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.300 | 0.318 [-5.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3563 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1750: spike: one training batch at 0.799 nats against a mean of 0.365 before it
- step 2150: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4200: best validation_kl on the probe batch: 0.294 nats
- step 4700: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.211 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.66 | 1.35 | 3900 | 0.749 | 0.0551 | 0.00122 |
| 20 | 1.43 | 1.09 | 4030 | 0.738 | 0.163 | 0.00335 |
| 40 | 0.801 | 0.823 | 3650 | 0.763 | 0.358 | 0.00715 |
| 60 | 0.639 | 0.664 | 3580 | 0.770 | 0.540 | 0.01000 |
| 120 | 0.524 | 0.547 | 3600 | 0.772 | 1.07 | 0.0146 |
| 220 | 0.468 | 0.485 | 3560 | 0.771 | 1.68 | 0.0183 |
| 420 | 0.423 | 0.430 | 3540 | 0.770 | 2.50 | 0.0220 |
| 800 | 0.390 | 0.406 | 3550 | 0.771 | 3.62 | 0.0264 |
| 1450 | 0.369 | 0.372 | 3540 | 0.767 | 4.88 | 0.0313 |
| 2700 | 0.331 | 0.337 | 3540 | 0.764 | 6.16 | 0.0361 |
| 5000 | 0.300 | 0.312 | 3560 | 0.761 | 6.66 | 0.0381 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.597 | 0.163 | 0.240 | 0.0559 | 0.779 | 0.706 |
| 1 | 132 | 0.494 | 0.171 | 0.335 | 0.0450 | 1.04 | 0.958 |
| 2 | 131 | 0.526 | 0.174 | 0.300 | 0.0507 | 1.11 | 1.03 |
| 3 | 133 | 0.585 | 0.146 | 0.269 | 0.0444 | 1.15 | 1.07 |
| 4 | 132 | 0.650 | 0.156 | 0.194 | 0.0457 | 1.19 | 1.09 |
| 5 | 128 | 0.665 | 0.159 | 0.177 | 0.0417 | 1.16 | 1.09 |
| 6 | 127 | 0.719 | 0.154 | 0.126 | 0.0414 | 1.22 | 1.13 |
| 7 | 125 | 0.704 | 0.144 | 0.151 | 0.0318 | 1.20 | 1.16 |
| 8 | 125 | 0.701 | 0.147 | 0.152 | 0.0253 | 1.25 | 1.16 |
| 9 | 123 | 0.680 | 0.134 | 0.186 | 0.0231 | 1.21 | 1.18 |
| 10 | 124 | 0.617 | 0.125 | 0.258 | 0.0237 | 1.19 | 1.22 |
| 11 | 124 | 0.693 | 0.125 | 0.183 | 0.0208 | 1.21 | 1.22 |
| 12 | 123 | 0.680 | 0.125 | 0.194 | 0.0197 | 1.23 | 1.23 |
| 13 | 126 | 0.690 | 0.124 | 0.185 | 0.0160 | 1.25 | 1.26 |
| 14 | 128 | 0.697 | 0.119 | 0.184 | 0.0166 | 1.26 | 1.29 |
| 15 | 128 | 0.651 | 0.116 | 0.233 | 0.0189 | 1.30 | 1.34 |
| 16 | 128 | 0.737 | 0.0844 | 0.179 | 0.0271 | 1.31 | 1.43 |
| 17 | 128 | 0.711 | 0.0741 | 0.215 | 0.0169 | 1.46 | 1.45 |
| 18 | 127 | 0.715 | 0.0697 | 0.216 | 0.0189 | 1.45 | 1.52 |
| 19 | 128 | 0.708 | 0.0512 | 0.241 | 0.0241 | 1.42 | 1.57 |
| 20 | 127 | 0.667 | 0.0416 | 0.292 | 0.0183 | 1.40 | 1.60 |
| 21 | 126 | 0.640 | 0.0298 | 0.331 | 0.0149 | 1.39 | 1.60 |
| 22 | 126 | 0.601 | 0.0254 | 0.373 | 0.00996 | 1.38 | 1.57 |
| 23 | 125 | 0.626 | 0.0235 | 0.350 | 0.00768 | 1.39 | 1.54 |
| 24 | 126 | 0.569 | 0.0184 | 0.413 | 0.00769 | 1.36 | 1.54 |
| 25 | 127 | 0.593 | 0.0183 | 0.389 | 0.00858 | 1.36 | 1.55 |
| 26 | 129 | 0.607 | 0.0150 | 0.378 | 0.0145 | 1.34 | 1.58 |
| 27 | 131 | 0.390 | 0.00498 | 0.605 | 0.0121 | 0.968 | 1.53 |

## h. Anomalies

- none flagged
