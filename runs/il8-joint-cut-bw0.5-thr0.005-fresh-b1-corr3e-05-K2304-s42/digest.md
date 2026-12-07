# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 1783 against K 2304, -22.6%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.76% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.683 against train_kl_window_mean 0.755 over the last 10% of steps (-9.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.711 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.644 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.678 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1783 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: spike: one training batch at 4.56 nats against a mean of 1.05 before it
- step 800: selection numbers at 90% of their final movement
- step 1550: spike: one training batch at 3.12 nats against a mean of 1.05 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 2150: bypass matrix at 90% of its final norm
- step 2200: re-mixing matrix at 90% of its final change
- step 2550: spike: one training batch at 3.59 nats against a mean of 0.917 before it
- step 4300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4450: best validation_kl on the probe batch: 0.670 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.345 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.04 | - | 2030 | - | 0 | 0.504 | 0 | 0 |
| 10 | 5.33 | 5.37 | 3900 | 0.971 | 0.000597 | 0.513 | 0.177 | 0.00381 |
| 20 | 1.88 | 3.58 | 6250 | 3.81 | 0.00270 | 0.345 | 0.508 | 0.00799 |
| 40 | 0.818 | 1.03 | 7460 | 8.74 | 0.0221 | 0.296 | 1.16 | 0.0118 |
| 60 | 0.745 | 0.865 | 6980 | 12.7 | 0.0664 | 0.314 | 1.77 | 0.0146 |
| 120 | 0.753 | 0.846 | 4840 | 20.9 | 0.287 | 0.406 | 3.93 | 0.0215 |
| 220 | 0.785 | 0.929 | 3270 | 27.9 | 0.610 | 0.479 | 6.71 | 0.0300 |
| 420 | 0.890 | 1.07 | 2320 | 31.5 | 1.05 | 0.482 | 10.2 | 0.0391 |
| 800 | 1.59 | 1.37 | 2180 | 31.2 | 1.42 | 0.439 | 16.5 | 0.0523 |
| 1450 | 0.952 | 1.03 | 2120 | 25.9 | 1.52 | 0.467 | 20.7 | 0.0332 |
| 2700 | 0.948 | 0.912 | 1900 | 13.7 | 1.59 | 0.467 | 25.7 | 0.0663 |
| 5000 | 0.678 | 0.747 | 1780 | 0 | 1.57 | 0.459 | 26.8 | 0.0652 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 11.4 | 0.247 | 0.509 | 0.244 | 0.399 | 1.02 | 4.92 | 4.93 |
| 1 | 41.1 | 0.252 | 0.562 | 0.186 | 0.0623 | 1.20 | 4.65 | 3.73 |
| 2 | 101 | 0.444 | 0.413 | 0.143 | 0.0304 | 1.47 | 4.47 | 3.61 |
| 3 | 50.0 | 0.512 | 0.343 | 0.145 | 0.0349 | 1.63 | 4.53 | 3.64 |
| 4 | 26.4 | 0.425 | 0.279 | 0.296 | 0.0433 | 1.56 | 4.52 | 3.68 |
| 5 | 49.9 | 0.508 | 0.233 | 0.259 | 0.0349 | 1.60 | 4.47 | 3.65 |
| 6 | 80.3 | 0.578 | 0.210 | 0.212 | 0.0524 | 1.72 | 4.24 | 3.68 |
| 7 | 56.5 | 0.627 | 0.237 | 0.135 | 0.0283 | 1.61 | 4.26 | 3.74 |
| 8 | 46.4 | 0.665 | 0.217 | 0.118 | 0.0458 | 1.70 | 4.28 | 3.76 |
| 9 | 33.5 | 0.638 | 0.221 | 0.141 | 0.0382 | 1.55 | 4.15 | 3.76 |
| 10 | 23.5 | 0.610 | 0.227 | 0.163 | 0.0410 | 1.46 | 4.39 | 3.73 |
| 11 | 24.8 | 0.590 | 0.236 | 0.175 | 0.0467 | 1.51 | 4.23 | 3.72 |
| 12 | 25.6 | 0.595 | 0.219 | 0.186 | 0.0474 | 1.53 | 4.35 | 3.74 |
| 13 | 23.1 | 0.598 | 0.241 | 0.161 | 0.0384 | 1.52 | 4.24 | 3.75 |
| 14 | 20.6 | 0.587 | 0.250 | 0.163 | 0.0403 | 1.48 | 4.28 | 3.76 |
| 15 | 18.4 | 0.596 | 0.265 | 0.138 | 0.0380 | 1.49 | 4.18 | 3.78 |
| 16 | 14.1 | 0.526 | 0.242 | 0.231 | 0.0319 | 1.38 | 4.17 | 3.79 |
| 17 | 12.1 | 0.541 | 0.274 | 0.185 | 0.0346 | 1.32 | 4.03 | 3.85 |
| 18 | 14.2 | 0.601 | 0.260 | 0.140 | 0.0323 | 1.34 | 4.16 | 3.90 |
| 19 | 17.0 | 0.567 | 0.212 | 0.221 | 0.0294 | 1.37 | 4.21 | 3.94 |
| 20 | 22.0 | 0.645 | 0.211 | 0.144 | 0.0284 | 1.49 | 4.41 | 3.98 |
| 21 | 24.6 | 0.708 | 0.194 | 0.0979 | 0.0347 | 1.50 | 4.48 | 4.03 |
| 22 | 27.2 | 0.710 | 0.145 | 0.145 | 0.0421 | 1.43 | 4.62 | 4.15 |
| 23 | 31.0 | 0.690 | 0.113 | 0.198 | 0.0436 | 1.49 | 4.71 | 4.24 |
| 24 | 41.8 | 0.666 | 0.0875 | 0.247 | 0.0324 | 1.61 | 4.63 | 4.30 |
| 25 | 62.5 | 0.731 | 0.0810 | 0.188 | 0.0265 | 1.83 | 4.73 | 4.36 |
| 26 | 85.6 | 0.718 | 0.0706 | 0.211 | 0.0227 | 1.96 | 4.82 | 4.41 |
| 27 | 86.1 | 0.729 | 0.0649 | 0.206 | 0.0249 | 1.96 | 4.82 | 4.48 |
| 28 | 71.8 | 0.706 | 0.0549 | 0.239 | 0.0269 | 1.87 | 4.80 | 4.54 |
| 29 | 115 | 0.681 | 0.0438 | 0.275 | 0.0177 | 2.05 | 4.84 | 4.57 |
| 30 | 136 | 0.643 | 0.0363 | 0.320 | 0.0159 | 2.11 | 4.89 | 4.61 |
| 31 | 135 | 0.647 | 0.0320 | 0.321 | 0.0173 | 2.13 | 4.82 | 4.65 |
| 32 | 96.2 | 0.672 | 0.0335 | 0.295 | 0.0275 | 2.00 | 4.87 | 4.77 |
| 33 | 71.3 | 0.585 | 0.0279 | 0.387 | 0.0263 | 1.85 | 4.65 | 4.82 |
| 34 | 42.5 | 0.300 | 0.0179 | 0.682 | 0.0771 | 1.42 | 4.40 | 4.81 |
| 35 | 44.1 | 0.417 | 0.0101 | 0.573 | 0.0754 | 0.401 | 3.09 | 4.62 |

## h. Anomalies

- layer 0 alone costs 0.399 nats, 11.4 times the median layer
- the mask needs a scale of 0.884 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.503
- the probe took 1410 of 10900 seconds, over the 10% allowed
- layers whose output is more than half bypass: [0, 1]
