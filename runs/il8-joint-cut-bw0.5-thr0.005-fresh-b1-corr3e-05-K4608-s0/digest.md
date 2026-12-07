# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s0

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K4608-s0
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 3846 against K 4608, -16.5%)
- NaN or spike: yes (0 non-finite values, 23 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.88% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.531 against train_kl_window_mean 0.593 over the last 10% of steps (-10.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.565 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.503 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.525 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3846 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: selection numbers at 90% of their final movement
- step 900: output_share_from_bypass at 90% of its final value
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2450: spike: one training batch at 2.76 nats against a mean of 0.731 before it
- step 2950: spike: one training batch at 2.64 nats against a mean of 0.699 before it
- step 3850: spike: one training batch at 2.20 nats against a mean of 0.634 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.524 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.319 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.69 | - | 4660 | - | 0 | 0.534 | 0 | 0 |
| 10 | 3.08 | 4.71 | 8730 | 1.58 | 0.000726 | 0.476 | 0.183 | 0.00361 |
| 20 | 0.958 | 1.63 | 11200 | 3.38 | 0.00268 | 0.388 | 0.516 | 0.00744 |
| 40 | 0.607 | 0.693 | 12600 | 7.07 | 0.0200 | 0.351 | 1.05 | 0.0100 |
| 60 | 0.554 | 0.629 | 11600 | 10.2 | 0.0630 | 0.376 | 1.55 | 0.0121 |
| 120 | 0.632 | 0.694 | 7770 | 16.3 | 0.284 | 0.475 | 3.76 | 0.0192 |
| 220 | 0.667 | 0.779 | 6060 | 21.0 | 0.593 | 0.502 | 6.52 | 0.0252 |
| 420 | 0.705 | 0.784 | 4690 | 23.1 | 0.996 | 0.502 | 10.2 | 0.0326 |
| 800 | 0.957 | 1.01 | 4430 | 22.0 | 1.24 | 0.480 | 15.4 | 0.0448 |
| 1450 | 0.758 | 0.837 | 3940 | 17.5 | 1.40 | 0.487 | 20.6 | 0.0489 |
| 2700 | 0.592 | 0.672 | 4070 | 4.62 | 1.39 | 0.490 | 24.8 | 0.0510 |
| 5000 | 0.525 | 0.602 | 3850 | 0 | 1.38 | 0.482 | 26.0 | 0.0509 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 27.1 | 0.318 | 0.395 | 0.287 | 0.0962 | 0.911 | 4.01 | 4.11 |
| 1 | 101 | 0.365 | 0.406 | 0.230 | 0.0371 | 1.11 | 4.34 | 3.48 |
| 2 | 206 | 0.477 | 0.370 | 0.153 | 0.0323 | 1.03 | 4.14 | 3.44 |
| 3 | 125 | 0.547 | 0.305 | 0.148 | 0.0447 | 1.34 | 4.37 | 3.46 |
| 4 | 49.5 | 0.435 | 0.253 | 0.312 | 0.0413 | 1.42 | 4.36 | 3.53 |
| 5 | 79.2 | 0.522 | 0.206 | 0.272 | 0.0312 | 1.40 | 4.31 | 3.55 |
| 6 | 96.4 | 0.577 | 0.196 | 0.227 | 0.0451 | 1.54 | 4.09 | 3.60 |
| 7 | 74.0 | 0.631 | 0.222 | 0.147 | 0.0281 | 1.44 | 4.10 | 3.65 |
| 8 | 70.2 | 0.666 | 0.207 | 0.126 | 0.0384 | 1.40 | 4.08 | 3.66 |
| 9 | 58.5 | 0.648 | 0.209 | 0.143 | 0.0335 | 1.25 | 3.93 | 3.65 |
| 10 | 45.3 | 0.622 | 0.210 | 0.168 | 0.0370 | 1.15 | 4.07 | 3.63 |
| 11 | 46.0 | 0.608 | 0.216 | 0.175 | 0.0366 | 1.20 | 4.03 | 3.63 |
| 12 | 49.9 | 0.609 | 0.203 | 0.188 | 0.0394 | 1.23 | 4.09 | 3.65 |
| 13 | 49.1 | 0.624 | 0.220 | 0.156 | 0.0343 | 1.23 | 4.06 | 3.65 |
| 14 | 44.5 | 0.621 | 0.224 | 0.154 | 0.0336 | 1.21 | 4.10 | 3.67 |
| 15 | 43.4 | 0.637 | 0.235 | 0.128 | 0.0341 | 1.25 | 4.14 | 3.70 |
| 16 | 37.1 | 0.569 | 0.213 | 0.218 | 0.0288 | 1.20 | 4.10 | 3.73 |
| 17 | 36.3 | 0.599 | 0.235 | 0.167 | 0.0295 | 1.21 | 4.06 | 3.80 |
| 18 | 40.1 | 0.643 | 0.231 | 0.125 | 0.0293 | 1.21 | 4.08 | 3.85 |
| 19 | 49.1 | 0.614 | 0.187 | 0.198 | 0.0265 | 1.23 | 4.21 | 3.91 |
| 20 | 57.4 | 0.683 | 0.186 | 0.130 | 0.0243 | 1.32 | 4.39 | 3.95 |
| 21 | 63.1 | 0.738 | 0.175 | 0.0869 | 0.0297 | 1.33 | 4.44 | 4.00 |
| 22 | 65.0 | 0.730 | 0.136 | 0.134 | 0.0340 | 1.29 | 4.50 | 4.13 |
| 23 | 73.0 | 0.714 | 0.104 | 0.181 | 0.0355 | 1.36 | 4.57 | 4.21 |
| 24 | 99.8 | 0.689 | 0.0808 | 0.231 | 0.0247 | 1.51 | 4.59 | 4.25 |
| 25 | 134 | 0.748 | 0.0743 | 0.177 | 0.0213 | 1.64 | 4.67 | 4.30 |
| 26 | 178 | 0.737 | 0.0634 | 0.200 | 0.0151 | 1.65 | 4.72 | 4.33 |
| 27 | 189 | 0.751 | 0.0565 | 0.193 | 0.0156 | 1.69 | 4.74 | 4.37 |
| 28 | 176 | 0.738 | 0.0444 | 0.217 | 0.0181 | 1.73 | 4.74 | 4.40 |
| 29 | 241 | 0.705 | 0.0363 | 0.259 | 0.0128 | 1.66 | 4.73 | 4.43 |
| 30 | 276 | 0.672 | 0.0296 | 0.299 | 0.0112 | 1.75 | 4.75 | 4.46 |
| 31 | 301 | 0.681 | 0.0253 | 0.294 | 0.0125 | 1.83 | 4.73 | 4.49 |
| 32 | 239 | 0.716 | 0.0260 | 0.258 | 0.0149 | 1.91 | 4.78 | 4.56 |
| 33 | 205 | 0.649 | 0.0213 | 0.329 | 0.0166 | 1.86 | 4.66 | 4.60 |
| 34 | 128 | 0.374 | 0.0144 | 0.612 | 0.0501 | 1.49 | 4.42 | 4.56 |
| 35 | 91.3 | 0.614 | 0.00595 | 0.381 | 0.0475 | 0.646 | 3.30 | 4.42 |

## h. Anomalies

- the mask needs a scale of 0.901 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.500
- the probe took 2740 of 25700 seconds, over the 10% allowed
