# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b8-corr3e-05-K3584-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b8-corr3e-05-K3584-s42
- parent: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
- git commit: e869a961c4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 40000 steps; mask kind threshold; correction recon_skip
- change from the parent: 160,000 contexts in place of 20,000, every context read once
- config diff from the parent:
  - optim.train_contexts: 20000 -> 160000
  - trainable.mask.average_from_step: 4750 -> 38000

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, F: the frozen form at 160,000 contexts at 128 a layer on Qwen3-1.7B (eight times this model's budget). Seed 42.

**Predictions**

- below top-k at the same tokens by about the 13.9% of 20,000 contexts on this seed
- far below its own 20,000-context value (0.3487): this model's runs are the most under-trained

## c. Health flags

- reached the count: no (active_count 3521 against K 3584, -1.8%)
- NaN or spike: yes (0 non-finite values, 87 of 839 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.34% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.266 against train_kl_window_mean 0.272 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.271 | 0.312 [-13.3%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.261 | 0.290 [-10.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.262 | 0.290 [-9.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3521 | 3584 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 40000 | 40000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 5250: spike: one training batch at 2.27 nats against a mean of 0.409 before it
- step 5400: spike: one training batch at 2.45 nats against a mean of 0.430 before it
- step 5900: selection numbers at 90% of their final movement
- step 11800: spike: one training batch at 2.39 nats against a mean of 0.375 before it
- step 14250: output_share_from_bypass at 90% of its final value
- step 15700: re-mixing matrix at 90% of its final change
- step 16800: bypass matrix at 90% of its final norm
- step 30100: correction_update_to_weight_ratio under 1e-4 from here on
- step 38750: best validation_kl on the probe batch: 0.259 nats
- step 40000: active_count never settles within 1% of K
- step 40000: multiplier within 1% of its final value (0.121) from here on
- step 40000: kept set never stops changing (final rate 0.206 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.735 | 0 | 0 |
| 10 | 2.06 | 2.59 | 3750 | 0.0887 | 0.000863 | 0.731 | 0.0896 | 0.000565 |
| 20 | 1.36 | 1.75 | 4670 | 0.658 | 0.00238 | 0.667 | 0.256 | 0.00145 |
| 50 | 0.685 | 0.945 | 5130 | 2.03 | 0.00874 | 0.629 | 0.668 | 0.00313 |
| 120 | 0.536 | 0.557 | 4470 | 4.90 | 0.102 | 0.660 | 1.56 | 0.00512 |
| 280 | 0.549 | 0.586 | 3330 | 5.28 | 0.299 | 0.647 | 2.98 | 0.00766 |
| 650 | 0.457 | 0.492 | 3260 | 2.83 | 0.334 | 0.640 | 4.98 | 0.00965 |
| 1450 | 0.401 | 0.435 | 3560 | 0.135 | 0.331 | 0.642 | 8.05 | 0.0115 |
| 3300 | 0.374 | 0.402 | 3550 | 0.119 | 0.400 | 0.612 | 13.2 | 0.0147 |
| 7600 | 0.363 | 0.385 | 3580 | 0.117 | 0.525 | 0.583 | 21.7 | 0.0202 |
| 17450 | 0.323 | 0.354 | 3510 | 0.141 | 0.589 | 0.549 | 29.8 | 0.0251 |
| 40000 | 0.262 | 0.280 | 3520 | 0.121 | 0.555 | 0.518 | 32.1 | 0.0267 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 73.8 | 0.464 | 0.330 | 0.206 | 0.109 | 0.282 | 4.89 | 4.44 |
| 1 | 50.3 | 0.448 | 0.264 | 0.289 | 0.0576 | 0.696 | 5.64 | 4.95 |
| 2 | 50.4 | 0.729 | 0.162 | 0.109 | 0.0601 | 0.717 | 6.22 | 5.26 |
| 3 | 49.0 | 0.483 | 0.239 | 0.278 | 0.0627 | 0.742 | 6.22 | 5.50 |
| 4 | 48.9 | 0.568 | 0.268 | 0.163 | 0.0585 | 0.792 | 6.13 | 5.71 |
| 5 | 70.2 | 0.623 | 0.242 | 0.135 | 0.0527 | 0.691 | 6.28 | 5.71 |
| 6 | 73.6 | 0.649 | 0.233 | 0.118 | 0.0526 | 0.750 | 6.43 | 5.91 |
| 7 | 54.2 | 0.643 | 0.221 | 0.136 | 0.0447 | 0.873 | 6.40 | 6.02 |
| 8 | 63.3 | 0.653 | 0.218 | 0.128 | 0.0421 | 0.836 | 6.63 | 6.09 |
| 9 | 70.9 | 0.640 | 0.182 | 0.178 | 0.0394 | 0.599 | 6.38 | 6.19 |
| 10 | 93.6 | 0.584 | 0.146 | 0.270 | 0.0374 | 0.423 | 6.39 | 6.25 |
| 11 | 89.6 | 0.663 | 0.163 | 0.175 | 0.0356 | 0.378 | 6.53 | 6.32 |
| 12 | 89.6 | 0.688 | 0.160 | 0.152 | 0.0312 | 0.367 | 6.63 | 6.40 |
| 13 | 90.2 | 0.692 | 0.158 | 0.150 | 0.0252 | 0.413 | 6.71 | 6.50 |
| 14 | 111 | 0.718 | 0.144 | 0.137 | 0.0224 | 0.372 | 6.55 | 6.59 |
| 15 | 136 | 0.707 | 0.121 | 0.172 | 0.0241 | 0.305 | 6.52 | 6.71 |
| 16 | 256 | 0.797 | 0.0701 | 0.133 | 0.0222 | 0.257 | 6.11 | 6.81 |
| 17 | 168 | 0.758 | 0.0599 | 0.182 | 0.0168 | 0.271 | 6.24 | 6.78 |
| 18 | 193 | 0.773 | 0.0541 | 0.173 | 0.0148 | 0.287 | 6.11 | 6.80 |
| 19 | 231 | 0.799 | 0.0354 | 0.165 | 0.0156 | 0.299 | 5.84 | 6.72 |
| 20 | 195 | 0.748 | 0.0273 | 0.225 | 0.0118 | 0.298 | 5.67 | 6.62 |
| 21 | 184 | 0.755 | 0.0204 | 0.224 | 0.0102 | 0.384 | 5.71 | 6.41 |
| 22 | 155 | 0.714 | 0.0174 | 0.269 | 0.00798 | 0.779 | 5.70 | 6.28 |
| 23 | 143 | 0.711 | 0.0167 | 0.272 | 0.00642 | 1.10 | 5.84 | 6.22 |
| 24 | 157 | 0.637 | 0.0117 | 0.351 | 0.00800 | 1.01 | 5.76 | 6.24 |
| 25 | 197 | 0.637 | 0.0104 | 0.353 | 0.00917 | 0.797 | 5.78 | 6.33 |
| 26 | 239 | 0.506 | 0.00907 | 0.485 | 0.0159 | 0.480 | 5.49 | 6.45 |
| 27 | 189 | 0.374 | 0.00409 | 0.622 | 0.117 | 0.336 | 4.62 | 6.43 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
