# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K4608-s42

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K4608-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4584 against K 4608, -0.5%)
- NaN or spike: yes (0 non-finite values, 26 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.502 against train_kl_window_mean 0.564 over the last 10% of steps (-11.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.556 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.500 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.498 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4584 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1050: output_share_from_bypass at 90% of its final value
- step 1050: spike: one training batch at 3.26 nats against a mean of 0.791 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 4200: spike: one training batch at 2.23 nats against a mean of 0.589 before it
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4550: active_count within 1% of K from here on
- step 4600: best validation_kl on the probe batch: 0.495 nats
- step 4750: spike: one training batch at 2.10 nats against a mean of 0.588 before it
- step 5000: kept set never stops changing (final rate 0.294 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.69 | - | 4640 | 0.536 | 0 | 0 |
| 10 | 3.64 | 4.54 | 7290 | 0.550 | 0.191 | 0.00394 |
| 20 | 1.28 | 2.27 | 5850 | 0.645 | 0.527 | 0.00858 |
| 40 | 0.842 | 1.02 | 5020 | 0.705 | 1.10 | 0.0125 |
| 60 | 0.756 | 0.898 | 4590 | 0.713 | 1.63 | 0.0153 |
| 120 | 0.702 | 0.784 | 4570 | 0.709 | 3.59 | 0.0209 |
| 220 | 0.874 | 1.08 | 4850 | 0.729 | 7.21 | 0.0325 |
| 420 | 0.629 | 0.751 | 4620 | 0.709 | 10.0 | 0.0329 |
| 800 | 0.707 | 0.757 | 4530 | 0.705 | 14.5 | 0.0377 |
| 1450 | 0.822 | 0.828 | 4710 | 0.713 | 20.4 | 0.0483 |
| 2700 | 0.652 | 0.701 | 4560 | 0.693 | 24.7 | 0.0494 |
| 5000 | 0.498 | 0.556 | 4580 | 0.673 | 25.7 | 0.0488 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 120 | 0.349 | 0.377 | 0.274 | 0.0702 | 3.68 | 3.81 |
| 1 | 140 | 0.337 | 0.436 | 0.227 | 0.0312 | 4.14 | 3.12 |
| 2 | 138 | 0.467 | 0.372 | 0.161 | 0.0298 | 4.09 | 3.17 |
| 3 | 140 | 0.538 | 0.296 | 0.166 | 0.0248 | 4.23 | 3.18 |
| 4 | 146 | 0.440 | 0.228 | 0.332 | 0.0257 | 4.32 | 3.34 |
| 5 | 144 | 0.517 | 0.188 | 0.296 | 0.0268 | 4.32 | 3.46 |
| 6 | 135 | 0.555 | 0.185 | 0.260 | 0.0363 | 4.08 | 3.53 |
| 7 | 134 | 0.629 | 0.213 | 0.159 | 0.0231 | 4.10 | 3.59 |
| 8 | 125 | 0.668 | 0.197 | 0.135 | 0.0314 | 4.09 | 3.58 |
| 9 | 127 | 0.653 | 0.197 | 0.150 | 0.0285 | 4.00 | 3.55 |
| 10 | 125 | 0.638 | 0.196 | 0.166 | 0.0336 | 4.08 | 3.52 |
| 11 | 123 | 0.627 | 0.202 | 0.171 | 0.0302 | 4.04 | 3.51 |
| 12 | 123 | 0.634 | 0.190 | 0.176 | 0.0313 | 4.11 | 3.50 |
| 13 | 121 | 0.649 | 0.204 | 0.147 | 0.0308 | 4.07 | 3.49 |
| 14 | 123 | 0.648 | 0.208 | 0.144 | 0.0301 | 4.12 | 3.49 |
| 15 | 123 | 0.672 | 0.211 | 0.117 | 0.0282 | 4.17 | 3.51 |
| 16 | 125 | 0.614 | 0.194 | 0.192 | 0.0269 | 4.12 | 3.54 |
| 17 | 122 | 0.647 | 0.212 | 0.142 | 0.0253 | 4.14 | 3.60 |
| 18 | 126 | 0.690 | 0.205 | 0.105 | 0.0254 | 4.06 | 3.63 |
| 19 | 124 | 0.659 | 0.165 | 0.175 | 0.0231 | 4.08 | 3.67 |
| 20 | 122 | 0.711 | 0.168 | 0.122 | 0.0222 | 4.30 | 3.69 |
| 21 | 124 | 0.759 | 0.160 | 0.0807 | 0.0243 | 4.34 | 3.78 |
| 22 | 123 | 0.753 | 0.123 | 0.124 | 0.0315 | 4.49 | 3.92 |
| 23 | 120 | 0.730 | 0.0937 | 0.177 | 0.0302 | 4.55 | 4.00 |
| 24 | 120 | 0.700 | 0.0725 | 0.227 | 0.0232 | 4.53 | 4.07 |
| 25 | 123 | 0.753 | 0.0682 | 0.179 | 0.0223 | 4.62 | 4.15 |
| 26 | 125 | 0.735 | 0.0601 | 0.205 | 0.0193 | 4.66 | 4.21 |
| 27 | 126 | 0.749 | 0.0541 | 0.197 | 0.0205 | 4.70 | 4.26 |
| 28 | 125 | 0.734 | 0.0432 | 0.223 | 0.0223 | 4.68 | 4.31 |
| 29 | 127 | 0.696 | 0.0356 | 0.268 | 0.0171 | 4.69 | 4.34 |
| 30 | 125 | 0.655 | 0.0297 | 0.315 | 0.0176 | 4.73 | 4.39 |
| 31 | 125 | 0.660 | 0.0265 | 0.314 | 0.0244 | 4.69 | 4.43 |
| 32 | 125 | 0.695 | 0.0272 | 0.278 | 0.0269 | 4.77 | 4.52 |
| 33 | 123 | 0.631 | 0.0223 | 0.347 | 0.0214 | 4.62 | 4.55 |
| 34 | 130 | 0.374 | 0.0138 | 0.612 | 0.0430 | 4.41 | 4.51 |
| 35 | 137 | 0.628 | 0.00544 | 0.367 | 0.0487 | 3.15 | 4.33 |

## h. Anomalies

- the probe took 1410 of 11000 seconds, over the 10% allowed
