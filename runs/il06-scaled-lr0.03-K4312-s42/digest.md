# Digest: il06-scaled-lr0.03-K4312-s42

## a. Header

- run: il06-scaled-lr0.03-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: each layer's top-k ranks by magnitude times a trained scale per neuron (its log trained at rate 0.03 from 0, with the correction); still exactly 154 a layer at every token
- config diff from the parent:
  - optim.lr: 0.0001 -> 0.03
  - trainable.correction_lr: None -> 0.0001
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.kind: topk_layer -> topk_scaled
  - trainable.mask.score: magnitude -> (absent)
  - trainable.mask.seed: 0 -> (absent)
  - trainable.train: correction -> both

## b. Hypothesis and predictions

**Hypothesis**

F: under the correction the best selection is near magnitude ranking, so start there and learn the departures. At step 0 this run is the baseline.

**Predictions**

- validation_kl at step 0 equals the baseline's (1.64) and kept_overlap_with_topk is 1.00 at step 0
- F true: validation KL at exactly K below the joint arm's 0.297 and at least 5% below the baseline's 0.309; kept_share_inside_own_count_topk stays above 0.9 (a small departure that pays)
- F false, nothing to learn: within 2% of the baseline with selection_movement_from_start under 0.05
- F false, noise: above the baseline, with kept_overlap_with_topk falling steadily (the scales random-walk away from a good start); expected first at the highest rate
- selection_gradient_half_batch_sign_agreement near 0.50, as for thresholds

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.39% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.352 against train_kl_window_mean 0.362 over the last 10% of steps (-2.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.360 | 0.309 [+16.4%] | 0.611 [-41.0%] | 0.297 [+21.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.347 | 0.294 [+18.0%] | 0.590 [-41.1%] | 0.289 [+20.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.347 | 0.294 [+18.0%] | 0.600 [-42.1%] | 0.289 [+20.1%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 310: spike: one training batch at 1.26 nats against a mean of 0.520 before it
- step 350: spike: one training batch at 1.42 nats against a mean of 0.527 before it
- step 1250: spike: one training batch at 1.43 nats against a mean of 0.534 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2150: bypass matrix at 90% of its final norm
- step 2200: re-mixing matrix at 90% of its final change
- step 3350: selection numbers at 90% of their final movement
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.347 nats
- step 5000: kept set never stops changing (final rate 0.186 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 1.64 | - | 4310 | 0 | 1.00 | 0 | 0 |
| 10 | 0.985 | 1.13 | 4310 | 0.00517 | 0.989 | 0.151 | 0.00304 |
| 20 | 0.749 | 0.836 | 4310 | 0.0134 | 0.973 | 0.368 | 0.00676 |
| 40 | 0.734 | 0.637 | 4310 | 0.0328 | 0.941 | 0.783 | 0.0116 |
| 60 | 0.854 | 0.587 | 4310 | 0.0557 | 0.908 | 1.20 | 0.0141 |
| 120 | 0.553 | 0.533 | 4310 | 0.151 | 0.793 | 2.94 | 0.0219 |
| 220 | 0.531 | 0.505 | 4310 | 0.273 | 0.702 | 4.72 | 0.0270 |
| 420 | 0.558 | 0.529 | 4310 | 0.475 | 0.616 | 7.47 | 0.0361 |
| 800 | 0.512 | 0.520 | 4310 | 0.812 | 0.556 | 10.8 | 0.0459 |
| 1450 | 0.490 | 0.475 | 4310 | 1.33 | 0.538 | 14.0 | 0.0532 |
| 2700 | 0.424 | 0.439 | 4310 | 1.99 | 0.558 | 16.9 | 0.0607 |
| 5000 | 0.347 | 0.370 | 4310 | 2.42 | 0.576 | 17.7 | 0.0629 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.463 | 0.340 | 0.196 | 0.0977 | 1.62 | 2.73 | 2.13 |
| 1 | 154 | 0.447 | 0.292 | 0.261 | 0.0918 | 1.23 | 2.85 | 2.34 |
| 2 | 154 | 0.482 | 0.307 | 0.211 | 0.0915 | 1.63 | 3.16 | 2.62 |
| 3 | 154 | 0.545 | 0.256 | 0.199 | 0.0800 | 1.58 | 3.25 | 2.72 |
| 4 | 154 | 0.600 | 0.257 | 0.143 | 0.0750 | 1.73 | 3.26 | 2.78 |
| 5 | 154 | 0.601 | 0.258 | 0.140 | 0.0674 | 1.94 | 3.27 | 2.76 |
| 6 | 154 | 0.650 | 0.251 | 0.0997 | 0.0557 | 1.98 | 3.40 | 2.83 |
| 7 | 154 | 0.639 | 0.236 | 0.124 | 0.0418 | 1.92 | 3.41 | 2.86 |
| 8 | 154 | 0.640 | 0.235 | 0.125 | 0.0368 | 1.87 | 3.45 | 2.85 |
| 9 | 154 | 0.632 | 0.213 | 0.155 | 0.0336 | 1.87 | 3.30 | 2.87 |
| 10 | 154 | 0.592 | 0.191 | 0.218 | 0.0336 | 2.10 | 3.24 | 2.91 |
| 11 | 154 | 0.655 | 0.194 | 0.150 | 0.0264 | 2.14 | 3.29 | 2.93 |
| 12 | 154 | 0.650 | 0.189 | 0.161 | 0.0263 | 2.23 | 3.31 | 2.95 |
| 13 | 154 | 0.657 | 0.191 | 0.152 | 0.0223 | 2.18 | 3.34 | 3.00 |
| 14 | 154 | 0.673 | 0.176 | 0.151 | 0.0236 | 2.28 | 3.32 | 3.06 |
| 15 | 154 | 0.639 | 0.162 | 0.198 | 0.0264 | 2.46 | 3.35 | 3.15 |
| 16 | 154 | 0.725 | 0.119 | 0.156 | 0.0334 | 2.64 | 3.21 | 3.29 |
| 17 | 154 | 0.714 | 0.104 | 0.182 | 0.0229 | 2.77 | 3.43 | 3.32 |
| 18 | 154 | 0.720 | 0.0948 | 0.185 | 0.0223 | 3.00 | 3.46 | 3.41 |
| 19 | 154 | 0.718 | 0.0739 | 0.208 | 0.0267 | 3.30 | 3.42 | 3.54 |
| 20 | 154 | 0.683 | 0.0628 | 0.254 | 0.0219 | 3.35 | 3.48 | 3.61 |
| 21 | 154 | 0.669 | 0.0446 | 0.286 | 0.0188 | 3.30 | 3.44 | 3.64 |
| 22 | 154 | 0.627 | 0.0390 | 0.334 | 0.0157 | 2.97 | 3.57 | 3.63 |
| 23 | 154 | 0.643 | 0.0379 | 0.319 | 0.0164 | 2.75 | 3.71 | 3.66 |
| 24 | 154 | 0.591 | 0.0297 | 0.379 | 0.0158 | 2.92 | 3.75 | 3.73 |
| 25 | 154 | 0.616 | 0.0320 | 0.352 | 0.0191 | 3.24 | 3.81 | 3.86 |
| 26 | 154 | 0.614 | 0.0298 | 0.356 | 0.0283 | 3.69 | 3.61 | 4.00 |
| 27 | 154 | 0.416 | 0.0126 | 0.572 | 0.0387 | 2.94 | 2.78 | 3.80 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
