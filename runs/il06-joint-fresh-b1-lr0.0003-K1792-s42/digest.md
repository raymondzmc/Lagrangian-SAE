# Digest: il06-joint-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il06-joint-fresh-b1-lr0.0003-K1792-s42
- parent: il06-joint-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 1 times 40,000 contexts, each read once; the correction at 0.0003
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]
  - trainable.correction_lr: 0.0001 -> 0.0003

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: yes (active_count 1789 against K 1792, -0.2%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.67% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.422 against train_kl_window_mean 0.427 over the last 10% of steps (-1.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.428 | 0.481 [-11.1%] | 0.989 [-56.8%] | 0.379 [+12.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.413 | 0.460 [-10.3%] | 0.961 [-57.0%] | 0.363 [+13.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.413 | 0.460 [-10.3%] | 0.957 [-56.8%] | 0.362 [+14.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1789 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1250: spike: one training batch at 1.52 nats against a mean of 0.679 before it
- step 1400: selection numbers at 90% of their final movement
- step 1900: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 1.58 nats against a mean of 0.554 before it
- step 3100: spike: one training batch at 1.36 nats against a mean of 0.546 before it
- step 3850: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.413 nats
- step 5000: multiplier within 1% of its final value (0.0149) from here on
- step 5000: kept set never stops changing (final rate 0.234 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000265)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 2.72 | 3.34 | 4520 | 2.22 | 0.00543 | 0.191 | 0.385 | 0.00850 |
| 20 | 1.38 | 1.76 | 4490 | 4.04 | 0.0232 | 0.200 | 0.924 | 0.0173 |
| 40 | 0.934 | 0.992 | 3350 | 5.76 | 0.117 | 0.255 | 1.86 | 0.0238 |
| 60 | 0.883 | 0.892 | 2190 | 6.13 | 0.270 | 0.296 | 2.67 | 0.0283 |
| 120 | 0.979 | 1.00 | 1780 | 5.98 | 0.513 | 0.340 | 7.06 | 0.0460 |
| 220 | 0.807 | 0.769 | 1730 | 5.44 | 0.609 | 0.356 | 10.7 | 0.0502 |
| 420 | 0.773 | 0.771 | 1720 | 4.59 | 0.806 | 0.384 | 16.7 | 0.0664 |
| 800 | 0.694 | 0.746 | 1730 | 2.74 | 0.963 | 0.403 | 23.3 | 0.0775 |
| 1450 | 0.655 | 0.664 | 1710 | 0.521 | 1.12 | 0.411 | 31.4 | 0.0897 |
| 2700 | 0.572 | 0.576 | 1790 | 0.143 | 1.22 | 0.420 | 39.1 | 0.102 |
| 5000 | 0.413 | 0.427 | 1790 | 0.0149 | 1.23 | 0.411 | 41.4 | 0.106 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 54.0 | 0.356 | 0.483 | 0.161 | 0.159 | 0.450 | 5.64 | 4.06 |
| 1 | 31.8 | 0.361 | 0.443 | 0.196 | 0.158 | 0.980 | 6.93 | 4.77 |
| 2 | 29.6 | 0.377 | 0.443 | 0.180 | 0.149 | 0.910 | 7.50 | 5.27 |
| 3 | 27.9 | 0.473 | 0.368 | 0.159 | 0.121 | 0.980 | 7.68 | 5.33 |
| 4 | 31.9 | 0.549 | 0.338 | 0.112 | 0.118 | 1.02 | 7.65 | 5.39 |
| 5 | 39.3 | 0.527 | 0.347 | 0.126 | 0.105 | 0.962 | 7.75 | 5.23 |
| 6 | 41.1 | 0.576 | 0.336 | 0.0876 | 0.0857 | 0.959 | 8.15 | 5.33 |
| 7 | 36.0 | 0.567 | 0.320 | 0.113 | 0.0699 | 0.962 | 7.99 | 5.36 |
| 8 | 37.3 | 0.567 | 0.317 | 0.116 | 0.0637 | 0.897 | 7.94 | 5.28 |
| 9 | 36.0 | 0.551 | 0.302 | 0.148 | 0.0598 | 0.883 | 7.60 | 5.46 |
| 10 | 39.7 | 0.508 | 0.287 | 0.205 | 0.0607 | 0.927 | 7.35 | 5.74 |
| 11 | 40.9 | 0.535 | 0.312 | 0.154 | 0.0495 | 0.969 | 7.80 | 5.97 |
| 12 | 38.8 | 0.534 | 0.307 | 0.159 | 0.0427 | 0.982 | 7.73 | 5.97 |
| 13 | 37.4 | 0.537 | 0.311 | 0.153 | 0.0416 | 1.01 | 7.70 | 6.15 |
| 14 | 45.6 | 0.558 | 0.287 | 0.154 | 0.0436 | 1.05 | 7.87 | 6.28 |
| 15 | 46.9 | 0.525 | 0.266 | 0.209 | 0.0592 | 1.08 | 7.79 | 6.74 |
| 16 | 83.8 | 0.625 | 0.202 | 0.174 | 0.0625 | 1.08 | 7.81 | 7.02 |
| 17 | 65.2 | 0.674 | 0.164 | 0.162 | 0.0533 | 1.23 | 8.10 | 7.22 |
| 18 | 82.4 | 0.677 | 0.160 | 0.163 | 0.0506 | 1.37 | 8.35 | 7.84 |
| 19 | 108 | 0.694 | 0.128 | 0.178 | 0.0547 | 1.41 | 8.28 | 8.34 |
| 20 | 100 | 0.681 | 0.111 | 0.207 | 0.0430 | 1.56 | 8.19 | 8.60 |
| 21 | 109 | 0.678 | 0.0820 | 0.240 | 0.0405 | 1.98 | 8.13 | 8.76 |
| 22 | 86.1 | 0.640 | 0.0780 | 0.282 | 0.0331 | 2.37 | 8.32 | 8.67 |
| 23 | 81.9 | 0.643 | 0.0731 | 0.284 | 0.0298 | 2.80 | 8.60 | 8.65 |
| 24 | 87.3 | 0.581 | 0.0633 | 0.356 | 0.0295 | 2.95 | 8.56 | 8.86 |
| 25 | 105 | 0.597 | 0.0655 | 0.337 | 0.0268 | 2.82 | 8.63 | 9.32 |
| 26 | 149 | 0.602 | 0.0557 | 0.342 | 0.0483 | 2.53 | 8.14 | 9.70 |
| 27 | 117 | 0.432 | 0.0276 | 0.540 | 0.191 | 2.82 | 6.29 | 9.74 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.506
