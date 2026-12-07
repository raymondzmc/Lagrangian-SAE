# Digest: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K9216-s42

## a. Header

- run: il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K9216-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 8202 against K 9216, -11.0%)
- NaN or spike: yes (0 non-finite values, 30 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.420 against train_kl_window_mean 0.489 over the last 10% of steps (-14.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.468 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.408 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.411 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 8202 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 190: spike: one training batch at 5.60 nats against a mean of 0.582 before it
- step 800: selection numbers at 90% of their final movement
- step 1300: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 2.47 nats against a mean of 0.665 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3500: spike: one training batch at 1.83 nats against a mean of 0.526 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.410 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.257 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.80 | - | 7800 | - | 0 | 0.643 | 0 | 0 |
| 10 | 1.44 | 3.07 | 16300 | 1.09 | 0.000818 | 0.517 | 0.202 | 0.00328 |
| 20 | 0.696 | 0.935 | 18100 | 2.40 | 0.00246 | 0.478 | 0.500 | 0.00619 |
| 40 | 0.457 | 0.576 | 20300 | 5.00 | 0.0151 | 0.433 | 0.984 | 0.00863 |
| 60 | 0.467 | 0.502 | 18800 | 6.99 | 0.0511 | 0.460 | 1.50 | 0.0104 |
| 120 | 0.500 | 0.558 | 13400 | 10.7 | 0.254 | 0.549 | 3.63 | 0.0162 |
| 220 | 0.788 | 0.974 | 11400 | 13.3 | 0.547 | 0.566 | 7.61 | 0.0341 |
| 420 | 0.615 | 0.681 | 8620 | 13.4 | 0.798 | 0.546 | 10.4 | 0.0337 |
| 800 | 0.642 | 0.727 | 8840 | 11.6 | 0.890 | 0.559 | 14.8 | 0.0368 |
| 1450 | 0.578 | 0.646 | 8800 | 7.62 | 0.942 | 0.547 | 19.4 | 0.0401 |
| 2700 | 0.498 | 0.617 | 8580 | 0.0911 | 1.01 | 0.558 | 24.3 | 0.0453 |
| 5000 | 0.411 | 0.483 | 8200 | 0 | 0.986 | 0.532 | 25.4 | 0.0441 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 81.9 | 0.362 | 0.349 | 0.289 | 0.0619 | 0.645 | 3.50 | 3.62 |
| 1 | 304 | 0.398 | 0.356 | 0.245 | 0.0225 | 0.885 | 4.29 | 3.15 |
| 2 | 382 | 0.499 | 0.334 | 0.167 | 0.0215 | 0.944 | 4.03 | 3.25 |
| 3 | 334 | 0.562 | 0.278 | 0.160 | 0.0168 | 1.10 | 4.22 | 3.27 |
| 4 | 135 | 0.444 | 0.221 | 0.335 | 0.0200 | 1.08 | 4.21 | 3.33 |
| 5 | 139 | 0.515 | 0.185 | 0.300 | 0.0237 | 0.999 | 4.15 | 3.47 |
| 6 | 143 | 0.554 | 0.182 | 0.263 | 0.0349 | 1.15 | 3.99 | 3.52 |
| 7 | 116 | 0.622 | 0.214 | 0.164 | 0.0235 | 1.08 | 4.00 | 3.58 |
| 8 | 116 | 0.663 | 0.198 | 0.139 | 0.0306 | 0.974 | 3.97 | 3.59 |
| 9 | 105 | 0.646 | 0.199 | 0.155 | 0.0289 | 0.854 | 3.90 | 3.58 |
| 10 | 89.3 | 0.624 | 0.202 | 0.174 | 0.0316 | 0.788 | 3.98 | 3.59 |
| 11 | 88.1 | 0.608 | 0.207 | 0.185 | 0.0302 | 0.799 | 3.92 | 3.60 |
| 12 | 97.0 | 0.614 | 0.194 | 0.192 | 0.0331 | 0.833 | 3.96 | 3.61 |
| 13 | 106 | 0.633 | 0.208 | 0.159 | 0.0297 | 0.830 | 3.98 | 3.61 |
| 14 | 96.8 | 0.631 | 0.212 | 0.157 | 0.0315 | 0.825 | 3.97 | 3.62 |
| 15 | 104 | 0.659 | 0.215 | 0.126 | 0.0280 | 0.860 | 4.05 | 3.63 |
| 16 | 99.7 | 0.597 | 0.195 | 0.208 | 0.0252 | 0.833 | 4.03 | 3.68 |
| 17 | 111 | 0.638 | 0.209 | 0.153 | 0.0241 | 0.843 | 4.12 | 3.74 |
| 18 | 130 | 0.686 | 0.202 | 0.112 | 0.0240 | 0.838 | 4.05 | 3.77 |
| 19 | 157 | 0.660 | 0.161 | 0.178 | 0.0217 | 0.847 | 4.13 | 3.83 |
| 20 | 159 | 0.711 | 0.166 | 0.122 | 0.0197 | 0.882 | 4.33 | 3.86 |
| 21 | 174 | 0.763 | 0.156 | 0.0810 | 0.0301 | 0.899 | 4.32 | 3.95 |
| 22 | 194 | 0.756 | 0.121 | 0.123 | 0.0255 | 0.857 | 4.43 | 4.11 |
| 23 | 206 | 0.735 | 0.0919 | 0.173 | 0.0236 | 0.922 | 4.52 | 4.16 |
| 24 | 257 | 0.712 | 0.0705 | 0.217 | 0.0171 | 1.03 | 4.55 | 4.22 |
| 25 | 299 | 0.768 | 0.0638 | 0.168 | 0.0158 | 1.11 | 4.61 | 4.25 |
| 26 | 331 | 0.749 | 0.0563 | 0.194 | 0.0123 | 1.15 | 4.63 | 4.28 |
| 27 | 365 | 0.767 | 0.0492 | 0.184 | 0.0117 | 1.18 | 4.66 | 4.30 |
| 28 | 369 | 0.756 | 0.0377 | 0.207 | 0.0128 | 1.18 | 4.66 | 4.32 |
| 29 | 398 | 0.718 | 0.0314 | 0.251 | 0.00848 | 1.22 | 4.64 | 4.33 |
| 30 | 455 | 0.682 | 0.0261 | 0.292 | 0.00791 | 1.27 | 4.68 | 4.36 |
| 31 | 513 | 0.695 | 0.0221 | 0.283 | 0.00828 | 1.33 | 4.62 | 4.37 |
| 32 | 483 | 0.730 | 0.0221 | 0.248 | 0.00849 | 1.35 | 4.66 | 4.41 |
| 33 | 453 | 0.672 | 0.0178 | 0.310 | 0.00934 | 1.36 | 4.55 | 4.42 |
| 34 | 350 | 0.417 | 0.0120 | 0.571 | 0.0273 | 1.12 | 4.33 | 4.35 |
| 35 | 259 | 0.638 | 0.00504 | 0.357 | 0.0253 | 0.625 | 3.21 | 4.17 |

## h. Anomalies

- the mask needs a scale of 0.927 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.502
- the probe took 2690 of 25200 seconds, over the 10% allowed
