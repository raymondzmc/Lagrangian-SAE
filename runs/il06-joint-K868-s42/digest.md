# Digest: il06-joint-K868-s42

## a. Header

- run: il06-joint-K868-s42
- parent: nq06-M-dual+rcorr-joint-K868-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 868 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

The arm under diagnosis at 1%. Explanation A: the correction, with 680 times more trained numbers, fits first and leaves the thresholds little to learn, so they stop near where they started. Explanation D: the count is held only on average and the scale solved at scoring disturbs a correction trained at another scale.

**Predictions**

- A: selection_movement_from_start reaches 90% of its final value before the re-mixing matrix does, and ends under half of the mask-alone run's; kept_overlap_with_reference_mask stays under 0.5. If the thresholds move as far as in the mask-alone run, A is refuted
- A: selection_gradient_half_batch_sign_agreement falls towards 0.5 as the correction grows
- D: gate_scale_for_exactly_k differs from 1 by more than 2% at the end and validation_kl_at_exactly_k differs from validation_kl by more than 2%. If both are within 2%, D is refuted
- B: output_share_from_bypass is as high as in the baseline
- validation KL at exactly K within 2% of the run of 26 Nov

## c. Health flags

- reached the count: no (active_count 857.1 against K 868.0, -1.3%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.27% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.473 against train_kl_window_mean 0.478 over the last 10% of steps (-1.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.473 | 0.557 [-15.2%] | 1.44 [-67.2%] | 0.471 (at its own count, 400 contexts) [+0.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.468 | 0.547 [-14.5%] | 1.41 [-66.9%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.468 | 0.547 [-14.5%] | 1.41 [-66.8%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 857.1 | 868.0 | 856.5 | - |
| trained numbers (count) | 58834944 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1600: spike: one training batch at 1.60 nats against a mean of 0.633 before it
- step 1900: selection numbers at 90% of their final movement
- step 2200: output_share_from_bypass at 90% of its final value
- step 2600: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 2900: spike: one training batch at 1.40 nats against a mean of 0.543 before it
- step 4200: spike: one training batch at 1.14 nats against a mean of 0.479 before it
- step 4650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.468 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.126) from here on
- step 5000: kept set never stops changing (final rate 0.238 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.65 | - | 1360 | - | 0 | 0.146 | 0 | 0 |
| 10 | 5.58 | 4.93 | 3370 | 2.42 | 0.00400 | 0.115 | 0.159 | 0.00436 |
| 20 | 3.30 | 3.44 | 2610 | 4.18 | 0.0171 | 0.150 | 0.382 | 0.00979 |
| 40 | 1.63 | 1.76 | 1920 | 6.63 | 0.0892 | 0.192 | 0.831 | 0.0182 |
| 60 | 1.29 | 1.38 | 1300 | 7.99 | 0.211 | 0.239 | 1.22 | 0.0237 |
| 120 | 1.12 | 1.14 | 760 | 7.70 | 0.460 | 0.264 | 2.33 | 0.0330 |
| 220 | 0.930 | 0.940 | 790 | 6.74 | 0.481 | 0.283 | 3.64 | 0.0380 |
| 420 | 0.825 | 0.797 | 784 | 5.25 | 0.566 | 0.300 | 5.86 | 0.0472 |
| 800 | 0.714 | 0.720 | 795 | 2.67 | 0.679 | 0.318 | 8.62 | 0.0544 |
| 1450 | 0.636 | 0.622 | 850 | 0.340 | 0.787 | 0.337 | 11.6 | 0.0617 |
| 2700 | 0.547 | 0.573 | 857 | 0.383 | 0.917 | 0.346 | 15.0 | 0.0715 |
| 5000 | 0.468 | 0.483 | 857 | 0.126 | 0.943 | 0.343 | 16.3 | 0.0759 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 21.1 | 0.475 | 0.287 | 0.237 | 0.0925 | 0.373 | 1.48 | 1.30 |
| 1 | 16.1 | 0.395 | 0.287 | 0.319 | 0.0758 | 0.674 | 2.18 | 1.80 |
| 2 | 14.6 | 0.418 | 0.317 | 0.266 | 0.0860 | 0.682 | 2.51 | 2.06 |
| 3 | 13.7 | 0.494 | 0.262 | 0.245 | 0.0812 | 0.766 | 2.84 | 2.23 |
| 4 | 15.6 | 0.567 | 0.260 | 0.173 | 0.0762 | 0.790 | 2.97 | 2.22 |
| 5 | 18.3 | 0.556 | 0.264 | 0.180 | 0.0672 | 0.750 | 2.91 | 2.17 |
| 6 | 19.6 | 0.615 | 0.258 | 0.127 | 0.0675 | 0.752 | 3.09 | 2.23 |
| 7 | 18.0 | 0.592 | 0.248 | 0.160 | 0.0484 | 0.745 | 3.00 | 2.28 |
| 8 | 17.2 | 0.584 | 0.254 | 0.162 | 0.0455 | 0.655 | 3.01 | 2.27 |
| 9 | 15.3 | 0.545 | 0.245 | 0.210 | 0.0441 | 0.620 | 2.82 | 2.38 |
| 10 | 16.7 | 0.484 | 0.225 | 0.291 | 0.0453 | 0.655 | 2.68 | 2.50 |
| 11 | 14.6 | 0.485 | 0.276 | 0.239 | 0.0392 | 0.667 | 2.66 | 2.56 |
| 12 | 13.4 | 0.488 | 0.283 | 0.229 | 0.0355 | 0.658 | 2.56 | 2.56 |
| 13 | 13.5 | 0.499 | 0.269 | 0.232 | 0.0303 | 0.656 | 2.54 | 2.64 |
| 14 | 15.0 | 0.518 | 0.257 | 0.225 | 0.0323 | 0.688 | 2.61 | 2.69 |
| 15 | 16.3 | 0.485 | 0.233 | 0.282 | 0.0378 | 0.717 | 2.67 | 2.92 |
| 16 | 28.0 | 0.590 | 0.177 | 0.232 | 0.0575 | 0.768 | 2.99 | 3.09 |
| 17 | 28.8 | 0.643 | 0.127 | 0.230 | 0.0369 | 0.925 | 3.33 | 3.20 |
| 18 | 36.2 | 0.641 | 0.127 | 0.232 | 0.0383 | 1.09 | 3.56 | 3.63 |
| 19 | 49.4 | 0.654 | 0.0984 | 0.247 | 0.0448 | 1.17 | 3.49 | 3.93 |
| 20 | 51.3 | 0.627 | 0.0846 | 0.288 | 0.0375 | 1.38 | 3.78 | 4.10 |
| 21 | 51.2 | 0.615 | 0.0631 | 0.322 | 0.0355 | 1.75 | 3.74 | 4.26 |
| 22 | 46.8 | 0.574 | 0.0571 | 0.369 | 0.0261 | 2.14 | 3.78 | 4.27 |
| 23 | 48.2 | 0.588 | 0.0542 | 0.358 | 0.0216 | 2.60 | 3.87 | 4.25 |
| 24 | 52.1 | 0.528 | 0.0438 | 0.428 | 0.0197 | 2.64 | 3.76 | 4.32 |
| 25 | 58.4 | 0.529 | 0.0462 | 0.424 | 0.0229 | 2.32 | 3.79 | 4.52 |
| 26 | 81.5 | 0.555 | 0.0390 | 0.406 | 0.0328 | 1.99 | 3.68 | 4.73 |
| 27 | 66.1 | 0.370 | 0.0149 | 0.616 | 0.0437 | 2.02 | 2.60 | 4.70 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.507
