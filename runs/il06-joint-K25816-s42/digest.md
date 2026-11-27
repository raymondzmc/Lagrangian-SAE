# Digest: il06-joint-K25816-s42

## a. Header

- run: il06-joint-K25816-s42
- parent: nq06-M-dual+rcorr-joint-K25816-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 25816 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

The arm under diagnosis at 30%. Explanation A: the correction, with 680 times more trained numbers, fits first and leaves the thresholds little to learn, so they stop near where they started. Explanation D: the count is held only on average and the scale solved at scoring disturbs a correction trained at another scale.

**Predictions**

- A: selection_movement_from_start reaches 90% of its final value before the re-mixing matrix does, and ends under half of the mask-alone run's; kept_overlap_with_reference_mask stays under 0.5. If the thresholds move as far as in the mask-alone run, A is refuted
- A: selection_gradient_half_batch_sign_agreement falls towards 0.5 as the correction grows
- D: gate_scale_for_exactly_k differs from 1 by more than 2% at the end and validation_kl_at_exactly_k differs from validation_kl by more than 2%. If both are within 2%, D is refuted
- B: output_share_from_bypass is as high as in the baseline
- validation KL at exactly K within 2% of the run of 26 Nov

## c. Health flags

- reached the count: yes (active_count 25655 against K 25816, -0.6%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.66% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.0623 against train_kl_window_mean 0.0637 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.0632 | 0.0875 [-27.8%] | 0.0793 [-20.2%] | 0.0626 (at its own count, 400 contexts) [+1.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.0620 | 0.0924 [-32.9%] | 0.0749 [-17.2%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.0616 | 0.0924 [-33.3%] | 0.0756 [-18.5%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 25655 | 25816 | 25674 | - |
| trained numbers (count) | 58834944 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 10: correction_update_to_weight_ratio under 1e-4 from here on
- step 110: active_count within 1% of K from here on
- step 1600: spike: one training batch at 0.194 nats against a mean of 0.0769 before it
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: output_share_from_bypass at 90% of its final value
- step 2200: selection numbers at 90% of their final movement
- step 2250: bypass matrix at 90% of its final norm
- step 3750: spike: one training batch at 0.201 nats against a mean of 0.0676 before it
- step 4850: spike: one training batch at 0.177 nats against a mean of 0.0645 before it
- step 4950: best validation_kl on the probe batch: 0.0615 nats
- step 5000: multiplier within 1% of its final value (0.164) from here on
- step 5000: kept set never stops changing (final rate 0.113 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.254 | - | 25600 | - | 0 | 0.647 | 0 | 0 |
| 10 | 0.240 | 0.248 | 25700 | 0.00497 | 0.00177 | 0.648 | 0.0142 | 0.000277 |
| 20 | 0.212 | 0.226 | 25900 | 0.000142 | 0.00506 | 0.648 | 0.0436 | 0.000879 |
| 40 | 0.171 | 0.181 | 26300 | 0.0490 | 0.0137 | 0.651 | 0.114 | 0.00220 |
| 60 | 0.147 | 0.155 | 26600 | 0.140 | 0.0238 | 0.655 | 0.183 | 0.00320 |
| 120 | 0.128 | 0.125 | 25700 | 0.225 | 0.0753 | 0.675 | 0.384 | 0.00490 |
| 220 | 0.110 | 0.109 | 25600 | 0.191 | 0.126 | 0.686 | 0.610 | 0.00604 |
| 420 | 0.102 | 0.0955 | 25600 | 0.183 | 0.195 | 0.697 | 0.889 | 0.00713 |
| 800 | 0.0845 | 0.0868 | 25700 | 0.171 | 0.282 | 0.703 | 1.24 | 0.00851 |
| 1450 | 0.0807 | 0.0777 | 25800 | 0.173 | 0.369 | 0.703 | 1.61 | 0.0102 |
| 2700 | 0.0713 | 0.0714 | 25700 | 0.165 | 0.439 | 0.699 | 1.93 | 0.0118 |
| 5000 | 0.0616 | 0.0642 | 25700 | 0.164 | 0.464 | 0.699 | 2.03 | 0.0126 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 1220 | 0.697 | 0.0646 | 0.239 | 0.00787 | 0.261 | 0.356 | 0.331 |
| 1 | 1150 | 0.609 | 0.0537 | 0.337 | 0.00618 | 0.292 | 0.360 | 0.328 |
| 2 | 1280 | 0.682 | 0.0510 | 0.267 | 0.00576 | 0.267 | 0.368 | 0.330 |
| 3 | 1320 | 0.696 | 0.0435 | 0.261 | 0.00428 | 0.279 | 0.370 | 0.340 |
| 4 | 1330 | 0.753 | 0.0449 | 0.202 | 0.00510 | 0.284 | 0.366 | 0.344 |
| 5 | 1340 | 0.780 | 0.0440 | 0.176 | 0.00421 | 0.287 | 0.362 | 0.337 |
| 6 | 1280 | 0.824 | 0.0442 | 0.131 | 0.00407 | 0.261 | 0.374 | 0.346 |
| 7 | 1180 | 0.801 | 0.0432 | 0.156 | 0.00385 | 0.227 | 0.372 | 0.353 |
| 8 | 1080 | 0.797 | 0.0448 | 0.158 | 0.00352 | 0.203 | 0.378 | 0.354 |
| 9 | 1030 | 0.757 | 0.0419 | 0.201 | 0.00356 | 0.216 | 0.373 | 0.361 |
| 10 | 970 | 0.694 | 0.0377 | 0.268 | 0.00320 | 0.253 | 0.365 | 0.362 |
| 11 | 963 | 0.780 | 0.0374 | 0.182 | 0.00281 | 0.263 | 0.372 | 0.358 |
| 12 | 930 | 0.766 | 0.0401 | 0.194 | 0.00279 | 0.295 | 0.377 | 0.360 |
| 13 | 839 | 0.773 | 0.0422 | 0.185 | 0.00261 | 0.336 | 0.381 | 0.366 |
| 14 | 820 | 0.779 | 0.0396 | 0.181 | 0.00261 | 0.366 | 0.384 | 0.376 |
| 15 | 837 | 0.737 | 0.0387 | 0.225 | 0.00269 | 0.379 | 0.386 | 0.385 |
| 16 | 943 | 0.805 | 0.0267 | 0.169 | 0.00253 | 0.428 | 0.386 | 0.396 |
| 17 | 790 | 0.757 | 0.0263 | 0.217 | 0.00247 | 0.442 | 0.412 | 0.409 |
| 18 | 800 | 0.766 | 0.0233 | 0.210 | 0.00252 | 0.476 | 0.413 | 0.422 |
| 19 | 863 | 0.755 | 0.0159 | 0.229 | 0.00239 | 0.490 | 0.407 | 0.427 |
| 20 | 783 | 0.702 | 0.0137 | 0.285 | 0.00223 | 0.544 | 0.402 | 0.439 |
| 21 | 720 | 0.660 | 0.0105 | 0.330 | 0.00208 | 0.658 | 0.408 | 0.441 |
| 22 | 604 | 0.612 | 0.00924 | 0.379 | 0.00190 | 0.825 | 0.402 | 0.441 |
| 23 | 527 | 0.637 | 0.00905 | 0.353 | 0.00172 | 0.986 | 0.405 | 0.440 |
| 24 | 504 | 0.582 | 0.00748 | 0.410 | 0.00170 | 1.08 | 0.401 | 0.440 |
| 25 | 516 | 0.625 | 0.00683 | 0.368 | 0.00170 | 1.13 | 0.402 | 0.443 |
| 26 | 612 | 0.634 | 0.00551 | 0.360 | 0.00176 | 1.10 | 0.403 | 0.453 |
| 27 | 415 | 0.370 | 0.00167 | 0.629 | 0.00168 | 1.86 | 0.315 | 0.449 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
