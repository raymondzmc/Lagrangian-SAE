# Digest: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42

## a. Header

- run: il8-band-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K1152-s42
- git commit: 50500323af
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- 10% to 20% above this model's top-k + trained correction (Qwen3-0.6B: 12% to 17%) and above the method

## c. Health flags

- reached the count: no (active_count 7298 against K 1152, +533.5%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.50% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.685 against train_kl_window_mean 0.768 over the last 10% of steps (-10.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.16 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.85 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.666 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7298 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 3.08 nats against a mean of 1.13 before it
- step 1200: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 2100: spike: one training batch at 2.65 nats against a mean of 0.959 before it
- step 2450: spike: one training batch at 2.55 nats against a mean of 0.893 before it
- step 5000: best validation_kl on the probe batch: 0.666 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.268 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 7.23 | - | 7930 | 0.0490 | 0 | 0 |
| 10 | 6.16 | 6.32 | 6930 | 0.0457 | 0.178 | 0.00704 |
| 20 | 5.77 | 5.75 | 5750 | 0.0512 | 0.462 | 0.0186 |
| 40 | 5.64 | 5.53 | 2330 | 0.0592 | 1.02 | 0.0363 |
| 60 | 5.66 | 5.44 | 1720 | 0.0962 | 1.52 | 0.0461 |
| 120 | 2.63 | 2.60 | 3830 | 0.168 | 5.74 | 0.0535 |
| 220 | 1.59 | 1.77 | 6320 | 0.121 | 11.1 | 0.0577 |
| 420 | 1.23 | 1.34 | 5430 | 0.145 | 16.1 | 0.0644 |
| 800 | 1.03 | 1.13 | 6190 | 0.128 | 21.1 | 0.0722 |
| 1450 | 0.955 | 1.03 | 6000 | 0.133 | 25.9 | 0.0770 |
| 2700 | 0.773 | 0.893 | 7530 | 0.108 | 30.3 | 0.0837 |
| 5000 | 0.666 | 0.758 | 7300 | 0.104 | 31.4 | 0.0845 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 29.7 | 0.274 | 0.434 | 0.292 | 0.0925 | 4.02 | 4.07 |
| 1 | 856 | 0.265 | 0.496 | 0.239 | 0.0355 | 4.39 | 3.55 |
| 2 | 1400 | 0.378 | 0.440 | 0.182 | 0.0284 | 4.50 | 3.61 |
| 3 | 1140 | 0.486 | 0.354 | 0.160 | 0.0368 | 4.86 | 3.76 |
| 4 | 269 | 0.423 | 0.286 | 0.291 | 0.0414 | 4.96 | 3.99 |
| 5 | 87.2 | 0.471 | 0.259 | 0.269 | 0.0378 | 5.11 | 4.14 |
| 6 | 68.0 | 0.551 | 0.232 | 0.217 | 0.0548 | 5.00 | 4.24 |
| 7 | 52.2 | 0.567 | 0.281 | 0.152 | 0.0293 | 5.23 | 4.34 |
| 8 | 60.9 | 0.612 | 0.259 | 0.128 | 0.0414 | 5.14 | 4.37 |
| 9 | 67.9 | 0.595 | 0.259 | 0.146 | 0.0366 | 5.03 | 4.38 |
| 10 | 77.4 | 0.583 | 0.252 | 0.165 | 0.0458 | 5.27 | 4.36 |
| 11 | 83.4 | 0.568 | 0.258 | 0.174 | 0.0396 | 5.27 | 4.35 |
| 12 | 96.4 | 0.570 | 0.249 | 0.182 | 0.0407 | 5.30 | 4.36 |
| 13 | 111 | 0.594 | 0.255 | 0.151 | 0.0337 | 5.32 | 4.36 |
| 14 | 128 | 0.602 | 0.260 | 0.138 | 0.0336 | 5.45 | 4.39 |
| 15 | 157 | 0.626 | 0.261 | 0.114 | 0.0349 | 5.47 | 4.39 |
| 16 | 181 | 0.589 | 0.232 | 0.179 | 0.0274 | 5.38 | 4.41 |
| 17 | 204 | 0.621 | 0.247 | 0.133 | 0.0280 | 5.42 | 4.44 |
| 18 | 221 | 0.668 | 0.235 | 0.0970 | 0.0341 | 5.30 | 4.45 |
| 19 | 220 | 0.645 | 0.193 | 0.162 | 0.0266 | 5.27 | 4.47 |
| 20 | 217 | 0.692 | 0.196 | 0.112 | 0.0246 | 5.47 | 4.52 |
| 21 | 203 | 0.739 | 0.183 | 0.0777 | 0.0359 | 5.47 | 4.57 |
| 22 | 204 | 0.730 | 0.146 | 0.124 | 0.0371 | 5.45 | 4.69 |
| 23 | 168 | 0.707 | 0.118 | 0.175 | 0.0411 | 5.54 | 4.81 |
| 24 | 150 | 0.671 | 0.0952 | 0.234 | 0.0320 | 5.56 | 4.91 |
| 25 | 136 | 0.724 | 0.0914 | 0.185 | 0.0321 | 5.63 | 5.00 |
| 26 | 117 | 0.698 | 0.0834 | 0.219 | 0.0253 | 5.67 | 5.08 |
| 27 | 104 | 0.696 | 0.0802 | 0.224 | 0.0301 | 5.69 | 5.16 |
| 28 | 95.6 | 0.669 | 0.0711 | 0.260 | 0.0331 | 5.66 | 5.27 |
| 29 | 76.4 | 0.612 | 0.0645 | 0.324 | 0.0304 | 5.65 | 5.33 |
| 30 | 67.8 | 0.555 | 0.0573 | 0.388 | 0.0292 | 5.58 | 5.39 |
| 31 | 59.1 | 0.545 | 0.0526 | 0.403 | 0.0324 | 5.55 | 5.45 |
| 32 | 54.9 | 0.576 | 0.0530 | 0.371 | 0.0319 | 5.63 | 5.60 |
| 33 | 50.0 | 0.496 | 0.0418 | 0.462 | 0.0314 | 5.15 | 5.67 |
| 34 | 47.6 | 0.238 | 0.0214 | 0.740 | 0.0505 | 4.87 | 5.74 |
| 35 | 44.7 | 0.164 | 0.0151 | 0.821 | 0.136 | 3.43 | 5.51 |

## h. Anomalies

- layers keeping over three times the uniform count (32.0): [1, 2, 3, 4, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27]
- the mask needs a scale of 2.14 on its selection numbers to keep exactly K
- the probe took 1090 of 3670 seconds, over the 10% allowed
