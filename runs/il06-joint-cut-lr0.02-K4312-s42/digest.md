# Digest: il06-joint-cut-lr0.02-K4312-s42

## a. Header

- run: il06-joint-cut-lr0.02-K4312-s42
- parent: il06-joint-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: thresholds are measured in the layer's cut-off and all start at 1 (rate 0.02), so the mask starts as a magnitude cut-off per layer; before, each neuron was measured in its own mean magnitude and started kept on the same share of tokens
- config diff from the parent:
  - optim.lr: 0.1 -> 0.02
  - trainable.mask.units: (absent) -> layer_cut

## b. Hypothesis and predictions

**Hypothesis**

F: the joint arm's thresholds spend the run moving towards magnitude ranking from a start far from it. Started at magnitude ranking, the same arm should end lower.

**Predictions**

- at step 0: kept_share_inside_own_count_topk is 1.00 and validation_kl is near the baseline's 1.64, not the joint arm's 3.56
- F true: validation KL at exactly K below the joint arm's 0.297 and at least 5% below the baseline's 0.309, with kept_share_inside_own_count_topk still above 0.9 at the end
- F false: at the joint arm's value or above; if the kept set drifts away from top-k (share under 0.8) and the KL is no better, the pull towards top-k seen in round 1 was not the whole story
- reached the count: within 1% of K, as the joint arm

## c. Health flags

- reached the count: yes (active_count 4293 against K 4312, -0.5%)
- NaN or spike: yes (0 non-finite values, 18 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.31% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.270 against train_kl_window_mean 0.280 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.277 | 0.309 [-10.4%] | 0.611 [-54.6%] | 0.297 [-6.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.264 | 0.294 [-10.2%] | 0.590 [-55.2%] | 0.289 [-8.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.263 | 0.294 [-10.6%] | 0.600 [-56.1%] | 0.289 [-9.0%] |
| active_count, final step (neurons per token; nearer K is better) | 4293 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 270: spike: one training batch at 1.89 nats against a mean of 0.496 before it
- step 1100: selection numbers at 90% of their final movement
- step 1750: output_share_from_bypass at 90% of its final value
- step 2050: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.53 nats against a mean of 0.365 before it
- step 3700: spike: one training batch at 1.59 nats against a mean of 0.300 before it
- step 4250: active_count within 1% of K from here on
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.263 nats
- step 5000: multiplier within 1% of its final value (0.0994) from here on
- step 5000: kept set never stops changing (final rate 0.197 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.75 | - | 4390 | - | 0 | 0.761 | 0 | 0 |
| 10 | 1.04 | 1.04 | 4900 | 0.133 | 0.00347 | 0.748 | 0.156 | 0.00306 |
| 20 | 0.657 | 0.734 | 4930 | 0.275 | 0.00880 | 0.755 | 0.374 | 0.00666 |
| 40 | 0.494 | 0.538 | 5050 | 0.700 | 0.0211 | 0.752 | 0.775 | 0.0112 |
| 60 | 0.447 | 0.498 | 4830 | 0.959 | 0.0411 | 0.756 | 1.19 | 0.0138 |
| 120 | 0.465 | 0.465 | 4200 | 0.955 | 0.136 | 0.730 | 2.81 | 0.0212 |
| 220 | 0.436 | 0.448 | 4150 | 0.808 | 0.205 | 0.693 | 4.67 | 0.0272 |
| 420 | 0.468 | 0.436 | 4190 | 0.576 | 0.295 | 0.656 | 7.82 | 0.0366 |
| 800 | 0.395 | 0.422 | 4280 | 0.225 | 0.368 | 0.627 | 10.7 | 0.0438 |
| 1450 | 0.405 | 0.392 | 4290 | 0.154 | 0.437 | 0.601 | 13.9 | 0.0516 |
| 2700 | 0.346 | 0.365 | 4320 | 0.149 | 0.467 | 0.584 | 16.4 | 0.0576 |
| 5000 | 0.263 | 0.282 | 4290 | 0.0994 | 0.444 | 0.570 | 16.9 | 0.0592 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 164 | 0.480 | 0.329 | 0.190 | 0.0801 | 0.290 | 2.77 | 2.26 |
| 1 | 98.8 | 0.446 | 0.300 | 0.254 | 0.0801 | 0.451 | 3.09 | 2.54 |
| 2 | 97.1 | 0.488 | 0.300 | 0.213 | 0.0851 | 0.454 | 3.21 | 2.65 |
| 3 | 90.9 | 0.546 | 0.256 | 0.198 | 0.0697 | 0.479 | 3.25 | 2.79 |
| 4 | 89.9 | 0.601 | 0.254 | 0.145 | 0.0608 | 0.502 | 3.24 | 2.85 |
| 5 | 103 | 0.603 | 0.256 | 0.142 | 0.0597 | 0.470 | 3.26 | 2.81 |
| 6 | 103 | 0.654 | 0.246 | 0.0998 | 0.0519 | 0.499 | 3.39 | 2.90 |
| 7 | 85.7 | 0.642 | 0.233 | 0.125 | 0.0400 | 0.539 | 3.38 | 2.94 |
| 8 | 85.0 | 0.639 | 0.235 | 0.126 | 0.0343 | 0.574 | 3.41 | 2.94 |
| 9 | 95.8 | 0.629 | 0.213 | 0.158 | 0.0329 | 0.510 | 3.31 | 2.96 |
| 10 | 119 | 0.593 | 0.193 | 0.214 | 0.0327 | 0.433 | 3.23 | 3.00 |
| 11 | 123 | 0.652 | 0.196 | 0.152 | 0.0275 | 0.417 | 3.31 | 3.00 |
| 12 | 126 | 0.649 | 0.191 | 0.160 | 0.0255 | 0.409 | 3.33 | 3.01 |
| 13 | 111 | 0.651 | 0.195 | 0.153 | 0.0228 | 0.488 | 3.33 | 3.05 |
| 14 | 133 | 0.673 | 0.178 | 0.150 | 0.0228 | 0.465 | 3.31 | 3.09 |
| 15 | 150 | 0.645 | 0.162 | 0.193 | 0.0270 | 0.397 | 3.27 | 3.15 |
| 16 | 264 | 0.743 | 0.112 | 0.145 | 0.0251 | 0.317 | 3.12 | 3.22 |
| 17 | 182 | 0.724 | 0.104 | 0.172 | 0.0218 | 0.357 | 3.23 | 3.27 |
| 18 | 214 | 0.737 | 0.0918 | 0.171 | 0.0185 | 0.335 | 3.26 | 3.34 |
| 19 | 282 | 0.743 | 0.0671 | 0.190 | 0.0175 | 0.346 | 3.20 | 3.39 |
| 20 | 241 | 0.711 | 0.0561 | 0.233 | 0.0154 | 0.300 | 3.12 | 3.42 |
| 21 | 222 | 0.691 | 0.0403 | 0.269 | 0.0131 | 0.320 | 3.08 | 3.39 |
| 22 | 170 | 0.647 | 0.0363 | 0.317 | 0.0104 | 0.504 | 3.13 | 3.33 |
| 23 | 151 | 0.666 | 0.0340 | 0.300 | 0.00936 | 0.662 | 3.23 | 3.31 |
| 24 | 161 | 0.613 | 0.0268 | 0.360 | 0.00864 | 0.651 | 3.22 | 3.33 |
| 25 | 194 | 0.645 | 0.0276 | 0.328 | 0.00825 | 0.497 | 3.28 | 3.41 |
| 26 | 262 | 0.645 | 0.0254 | 0.330 | 0.0134 | 0.307 | 3.08 | 3.49 |
| 27 | 176 | 0.426 | 0.0113 | 0.562 | 0.0326 | 0.462 | 2.43 | 3.38 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
