# Digest: il06-joint-K4312-s42

## a. Header

- run: il06-joint-K4312-s42
- parent: nq06-M-dual+rcorr-joint-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

The arm under diagnosis at 5%. Explanation A: the correction, with 680 times more trained numbers, fits first and leaves the thresholds little to learn, so they stop near where they started. Explanation D: the count is held only on average and the scale solved at scoring disturbs a correction trained at another scale.

**Predictions**

- A: selection_movement_from_start reaches 90% of its final value before the re-mixing matrix does, and ends under half of the mask-alone run's; kept_overlap_with_reference_mask stays under 0.5. If the thresholds move as far as in the mask-alone run, A is refuted
- A: selection_gradient_half_batch_sign_agreement falls towards 0.5 as the correction grows
- D: gate_scale_for_exactly_k differs from 1 by more than 2% at the end and validation_kl_at_exactly_k differs from validation_kl by more than 2%. If both are within 2%, D is refuted
- B: output_share_from_bypass is as high as in the baseline
- validation KL at exactly K within 2% of the run of 26 Nov

## c. Health flags

- reached the count: yes (active_count 4283 against K 4312, -0.7%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.51% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.293 against train_kl_window_mean 0.301 over the last 10% of steps (-2.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.297 | 0.309 [-4.0%] | 0.611 [-51.4%] | 0.294 (at its own count, 400 contexts) [+1.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.289 | 0.294 [-1.9%] | 0.590 [-51.0%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.289 | 0.294 [-1.8%] | 0.600 [-51.8%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 4283 | 4312 | 4232 | - |
| trained numbers (count) | 58834944 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1000: spike: one training batch at 3.83 nats against a mean of 0.417 before it
- step 1050: output_share_from_bypass at 90% of its final value
- step 1550: selection numbers at 90% of their final movement
- step 2000: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 0.950 nats against a mean of 0.370 before it
- step 4200: spike: one training batch at 0.881 nats against a mean of 0.302 before it
- step 4450: active_count within 1% of K from here on
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.289 nats
- step 5000: multiplier within 1% of its final value (0.104) from here on
- step 5000: kept set never stops changing (final rate 0.207 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.56 | - | 4420 | - | 0 | 0.292 | 0 | 0 |
| 10 | 1.94 | 2.20 | 7280 | 0.762 | 0.00734 | 0.283 | 0.170 | 0.00396 |
| 20 | 1.10 | 1.35 | 6670 | 1.31 | 0.0220 | 0.301 | 0.406 | 0.00833 |
| 40 | 0.711 | 0.790 | 5810 | 2.06 | 0.0902 | 0.349 | 0.821 | 0.0136 |
| 60 | 0.640 | 0.684 | 4620 | 2.23 | 0.205 | 0.394 | 1.16 | 0.0161 |
| 120 | 0.533 | 0.531 | 4150 | 1.78 | 0.320 | 0.430 | 2.41 | 0.0214 |
| 220 | 0.476 | 0.470 | 4230 | 1.50 | 0.423 | 0.457 | 3.92 | 0.0252 |
| 420 | 0.443 | 0.431 | 4190 | 1.04 | 0.559 | 0.471 | 6.04 | 0.0309 |
| 800 | 0.392 | 0.422 | 4300 | 0.425 | 0.733 | 0.481 | 9.23 | 0.0384 |
| 1450 | 0.435 | 0.425 | 4310 | 0.274 | 0.964 | 0.483 | 13.5 | 0.0552 |
| 2700 | 0.367 | 0.395 | 4250 | 0.138 | 1.09 | 0.486 | 15.9 | 0.0585 |
| 5000 | 0.289 | 0.305 | 4280 | 0.104 | 1.08 | 0.504 | 16.5 | 0.0592 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 160 | 0.433 | 0.385 | 0.182 | 0.135 | 0.519 | 2.84 | 2.31 |
| 1 | 93.6 | 0.360 | 0.401 | 0.239 | 0.383 | 0.913 | 3.05 | 2.55 |
| 2 | 90.8 | 0.454 | 0.322 | 0.224 | 0.177 | 0.758 | 3.01 | 2.60 |
| 3 | 84.0 | 0.517 | 0.266 | 0.217 | 0.118 | 0.822 | 3.06 | 2.67 |
| 4 | 87.5 | 0.586 | 0.258 | 0.156 | 0.134 | 0.815 | 3.05 | 2.71 |
| 5 | 100 | 0.587 | 0.252 | 0.161 | 0.111 | 0.736 | 3.00 | 2.67 |
| 6 | 105 | 0.644 | 0.246 | 0.111 | 0.0760 | 0.761 | 3.14 | 2.73 |
| 7 | 87.0 | 0.624 | 0.230 | 0.146 | 0.0659 | 0.770 | 3.08 | 2.78 |
| 8 | 84.1 | 0.624 | 0.234 | 0.142 | 0.0946 | 0.774 | 3.11 | 2.75 |
| 9 | 95.4 | 0.614 | 0.208 | 0.178 | 0.0793 | 0.795 | 3.03 | 2.80 |
| 10 | 120 | 0.575 | 0.187 | 0.238 | 0.0748 | 0.815 | 3.01 | 2.88 |
| 11 | 127 | 0.630 | 0.197 | 0.173 | 0.0481 | 0.826 | 3.13 | 2.90 |
| 12 | 124 | 0.632 | 0.192 | 0.176 | 0.0512 | 0.811 | 3.13 | 2.91 |
| 13 | 113 | 0.638 | 0.194 | 0.168 | 0.0515 | 0.859 | 3.12 | 2.96 |
| 14 | 138 | 0.660 | 0.180 | 0.160 | 0.0486 | 0.906 | 3.18 | 3.03 |
| 15 | 152 | 0.630 | 0.171 | 0.200 | 0.0460 | 0.912 | 3.18 | 3.15 |
| 16 | 265 | 0.740 | 0.112 | 0.148 | 0.0357 | 0.903 | 3.19 | 3.23 |
| 17 | 173 | 0.718 | 0.102 | 0.180 | 0.0262 | 0.996 | 3.30 | 3.30 |
| 18 | 210 | 0.731 | 0.0914 | 0.178 | 0.0203 | 1.12 | 3.34 | 3.37 |
| 19 | 270 | 0.737 | 0.0666 | 0.196 | 0.0202 | 1.13 | 3.25 | 3.43 |
| 20 | 238 | 0.707 | 0.0555 | 0.237 | 0.0159 | 1.29 | 3.20 | 3.46 |
| 21 | 224 | 0.687 | 0.0397 | 0.274 | 0.0146 | 1.62 | 3.16 | 3.45 |
| 22 | 172 | 0.644 | 0.0365 | 0.319 | 0.0110 | 2.04 | 3.20 | 3.40 |
| 23 | 152 | 0.662 | 0.0342 | 0.304 | 0.0106 | 2.44 | 3.29 | 3.37 |
| 24 | 162 | 0.609 | 0.0265 | 0.364 | 0.00994 | 2.59 | 3.29 | 3.39 |
| 25 | 200 | 0.641 | 0.0266 | 0.333 | 0.00913 | 2.48 | 3.30 | 3.48 |
| 26 | 271 | 0.644 | 0.0239 | 0.333 | 0.0131 | 2.32 | 3.12 | 3.52 |
| 27 | 183 | 0.434 | 0.00996 | 0.556 | 0.0247 | 3.50 | 2.32 | 3.44 |

## h. Anomalies

- layer 1 alone costs 0.383 nats, 7.88 times the median layer
- selection gradient is near noise at the end: half-batch sign agreement 0.500
