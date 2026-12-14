# Digest: il06-band-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il06-band-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind band; correction recon_skip
- change from the parent: the percentile-band mask of the Goodfire report in place of top-k, with the trained correction at the tuned arm's settings (our pairing)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.calibration_batches: 16 -> 63
  - trainable.calibration_contexts: (absent) -> 500
  - trainable.loss: (absent) -> kl
  - trainable.mask.initial_active: (absent) -> 3584.0
  - trainable.mask.k: [128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 128, 1... -> (absent)
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

M3 (C) of the published baselines. A fixed mask that keeps every neuron equally often is a worse selection than a magnitude cut-off, and the correction makes up part of that.

**Predictions**

- test KL about where top-k + trained correction is (0.3317), above the fixed cut-off and the method (0.2856)
- the count drifts above K while the correction trains, as the fixed cut-off's did

## c. Health flags

- reached the count: no (active_count 4606 against K 3584, +28.5%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.14% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.368 against train_kl_window_mean 0.359 over the last 10% of steps (+2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.390 | 0.334 [+16.9%] | - | 0.284 [+37.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.390 | 0.318 [+22.5%] | - | 0.273 [+43.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.363 | 0.318 [+14.2%] | - | 0.273 [+33.3%] |
| active_count, final step (neurons per token; nearer K is better) | 4606 | 3584 | - | 3581 |
| trained numbers (count) | 58748928 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 950: spike: one training batch at 1.66 nats against a mean of 0.553 before it
- step 1250: spike: one training batch at 1.33 nats against a mean of 0.521 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: output_share_from_bypass at 90% of its final value
- step 2550: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 1.59 nats against a mean of 0.421 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.363 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.271 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.65 | - | 3060 | 0.305 | 0 | 0 |
| 10 | 3.16 | 3.40 | 4370 | 0.317 | 0.180 | 0.00460 |
| 20 | 1.69 | 2.18 | 4270 | 0.326 | 0.428 | 0.00972 |
| 40 | 1.04 | 1.15 | 4160 | 0.332 | 0.904 | 0.0173 |
| 60 | 0.816 | 0.862 | 4280 | 0.335 | 1.28 | 0.0193 |
| 120 | 0.686 | 0.710 | 4280 | 0.335 | 2.60 | 0.0256 |
| 220 | 0.646 | 0.647 | 4060 | 0.334 | 4.29 | 0.0339 |
| 420 | 0.654 | 0.654 | 4670 | 0.336 | 6.90 | 0.0451 |
| 800 | 0.506 | 0.547 | 4630 | 0.339 | 9.95 | 0.0565 |
| 1450 | 0.475 | 0.494 | 4950 | 0.341 | 13.7 | 0.0692 |
| 2700 | 0.464 | 0.456 | 4900 | 0.341 | 17.0 | 0.0824 |
| 5000 | 0.363 | 0.363 | 4610 | 0.342 | 18.0 | 0.0861 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.468 | 0.341 | 0.191 | 0.0842 | 2.81 | 2.29 |
| 1 | 138 | 0.445 | 0.300 | 0.255 | 0.0686 | 3.24 | 2.56 |
| 2 | 148 | 0.492 | 0.293 | 0.215 | 0.0741 | 3.23 | 2.62 |
| 3 | 149 | 0.553 | 0.248 | 0.199 | 0.0582 | 3.20 | 2.65 |
| 4 | 167 | 0.614 | 0.246 | 0.140 | 0.0595 | 3.19 | 2.67 |
| 5 | 191 | 0.621 | 0.239 | 0.140 | 0.0514 | 3.16 | 2.58 |
| 6 | 200 | 0.670 | 0.227 | 0.103 | 0.0454 | 3.29 | 2.64 |
| 7 | 189 | 0.646 | 0.225 | 0.129 | 0.0334 | 3.25 | 2.68 |
| 8 | 198 | 0.650 | 0.221 | 0.129 | 0.0299 | 3.20 | 2.67 |
| 9 | 193 | 0.626 | 0.208 | 0.166 | 0.0286 | 3.13 | 2.72 |
| 10 | 190 | 0.569 | 0.200 | 0.231 | 0.0314 | 3.09 | 2.84 |
| 11 | 187 | 0.612 | 0.214 | 0.175 | 0.0254 | 3.21 | 2.89 |
| 12 | 189 | 0.622 | 0.205 | 0.173 | 0.0226 | 3.18 | 2.94 |
| 13 | 180 | 0.630 | 0.201 | 0.169 | 0.0184 | 3.21 | 3.03 |
| 14 | 184 | 0.634 | 0.198 | 0.169 | 0.0214 | 3.27 | 3.11 |
| 15 | 173 | 0.589 | 0.186 | 0.225 | 0.0264 | 3.32 | 3.31 |
| 16 | 166 | 0.655 | 0.153 | 0.192 | 0.0453 | 3.37 | 3.48 |
| 17 | 175 | 0.677 | 0.118 | 0.206 | 0.0269 | 3.68 | 3.62 |
| 18 | 167 | 0.668 | 0.122 | 0.210 | 0.0300 | 3.75 | 3.95 |
| 19 | 158 | 0.666 | 0.0970 | 0.237 | 0.0363 | 3.70 | 4.21 |
| 20 | 155 | 0.627 | 0.0885 | 0.285 | 0.0311 | 3.76 | 4.45 |
| 21 | 149 | 0.608 | 0.0691 | 0.322 | 0.0305 | 3.72 | 4.67 |
| 22 | 146 | 0.572 | 0.0635 | 0.365 | 0.0214 | 3.70 | 4.73 |
| 23 | 140 | 0.583 | 0.0633 | 0.354 | 0.0170 | 3.81 | 4.82 |
| 24 | 137 | 0.516 | 0.0534 | 0.430 | 0.0177 | 3.79 | 5.01 |
| 25 | 136 | 0.522 | 0.0578 | 0.421 | 0.0200 | 3.85 | 5.32 |
| 26 | 131 | 0.507 | 0.0531 | 0.440 | 0.0405 | 3.75 | 5.69 |
| 27 | 139 | 0.241 | 0.0274 | 0.732 | 0.128 | 2.85 | 5.75 |

## h. Anomalies

- the mask needs a scale of 1.11 on its selection numbers to keep exactly K
