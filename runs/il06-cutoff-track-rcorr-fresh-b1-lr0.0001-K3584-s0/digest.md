# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s0

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s0
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s0
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 128 a layer, seed 0.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 3558 against K 3584, -0.7%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.302 against train_kl_window_mean 0.310 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.308 | 0.338 [-9.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.299 | 0.326 [-8.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.299 | 0.326 [-8.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3558 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1150: spike: one training batch at 1.40 nats against a mean of 0.480 before it
- step 1250: spike: one training batch at 1.35 nats against a mean of 0.465 before it
- step 1500: spike: one training batch at 1.39 nats against a mean of 0.449 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4650: best validation_kl on the probe batch: 0.299 nats
- step 4900: active_count within 1% of K from here on
- step 4900: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.195 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.94 | - | 3690 | 0.750 | 0 | 0 |
| 10 | 1.45 | 1.29 | 4090 | 0.738 | 0.153 | 0.00302 |
| 20 | 0.894 | 0.928 | 3910 | 0.755 | 0.373 | 0.00673 |
| 40 | 0.609 | 0.648 | 3740 | 0.774 | 0.785 | 0.0121 |
| 60 | 0.546 | 0.576 | 3610 | 0.774 | 1.17 | 0.0149 |
| 120 | 0.494 | 0.524 | 3590 | 0.776 | 2.65 | 0.0209 |
| 220 | 0.465 | 0.480 | 3580 | 0.778 | 4.46 | 0.0272 |
| 420 | 0.448 | 0.448 | 3570 | 0.783 | 6.81 | 0.0341 |
| 800 | 0.469 | 0.454 | 3550 | 0.785 | 10.2 | 0.0442 |
| 1450 | 0.429 | 0.449 | 3540 | 0.786 | 14.0 | 0.0530 |
| 2700 | 0.363 | 0.375 | 3550 | 0.783 | 16.7 | 0.0597 |
| 5000 | 0.299 | 0.302 | 3560 | 0.772 | 17.4 | 0.0623 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.489 | 0.318 | 0.194 | 0.0810 | 2.63 | 2.14 |
| 1 | 133 | 0.455 | 0.294 | 0.252 | 0.0865 | 3.11 | 2.51 |
| 2 | 131 | 0.495 | 0.296 | 0.209 | 0.0668 | 3.28 | 2.63 |
| 3 | 133 | 0.554 | 0.250 | 0.196 | 0.0608 | 3.35 | 2.73 |
| 4 | 131 | 0.607 | 0.252 | 0.141 | 0.0583 | 3.29 | 2.80 |
| 5 | 128 | 0.613 | 0.249 | 0.138 | 0.0565 | 3.27 | 2.76 |
| 6 | 126 | 0.659 | 0.243 | 0.0987 | 0.0510 | 3.42 | 2.85 |
| 7 | 124 | 0.653 | 0.227 | 0.120 | 0.0373 | 3.41 | 2.88 |
| 8 | 125 | 0.653 | 0.226 | 0.122 | 0.0316 | 3.46 | 2.87 |
| 9 | 124 | 0.641 | 0.207 | 0.152 | 0.0299 | 3.35 | 2.88 |
| 10 | 125 | 0.597 | 0.190 | 0.213 | 0.0333 | 3.27 | 2.93 |
| 11 | 123 | 0.656 | 0.191 | 0.152 | 0.0279 | 3.28 | 2.93 |
| 12 | 122 | 0.651 | 0.189 | 0.160 | 0.0262 | 3.33 | 2.96 |
| 13 | 124 | 0.662 | 0.187 | 0.151 | 0.0216 | 3.35 | 3.00 |
| 14 | 126 | 0.673 | 0.174 | 0.153 | 0.0236 | 3.31 | 3.04 |
| 15 | 126 | 0.639 | 0.161 | 0.200 | 0.0273 | 3.31 | 3.15 |
| 16 | 126 | 0.718 | 0.122 | 0.160 | 0.0341 | 3.19 | 3.28 |
| 17 | 126 | 0.712 | 0.105 | 0.183 | 0.0245 | 3.46 | 3.33 |
| 18 | 125 | 0.718 | 0.0976 | 0.185 | 0.0260 | 3.47 | 3.45 |
| 19 | 127 | 0.715 | 0.0769 | 0.208 | 0.0312 | 3.34 | 3.60 |
| 20 | 126 | 0.686 | 0.0640 | 0.250 | 0.0235 | 3.28 | 3.65 |
| 21 | 126 | 0.669 | 0.0460 | 0.285 | 0.0202 | 3.23 | 3.63 |
| 22 | 126 | 0.631 | 0.0405 | 0.328 | 0.0134 | 3.28 | 3.57 |
| 23 | 125 | 0.649 | 0.0377 | 0.313 | 0.0115 | 3.39 | 3.55 |
| 24 | 127 | 0.595 | 0.0303 | 0.375 | 0.0109 | 3.39 | 3.58 |
| 25 | 130 | 0.617 | 0.0327 | 0.350 | 0.0124 | 3.45 | 3.68 |
| 26 | 133 | 0.626 | 0.0290 | 0.345 | 0.0205 | 3.28 | 3.79 |
| 27 | 133 | 0.438 | 0.0123 | 0.549 | 0.0320 | 2.49 | 3.67 |

## h. Anomalies

- none flagged
