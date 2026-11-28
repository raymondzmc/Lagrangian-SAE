# Digest: il06-scaled-lr0.003-K4312-s42

## a. Header

- run: il06-scaled-lr0.003-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: each layer's top-k ranks by magnitude times a trained scale per neuron (its log trained at rate 0.003 from 0, with the correction); still exactly 154 a layer at every token
- config diff from the parent:
  - optim.lr: 0.0001 -> 0.003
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
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.83% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.308 against train_kl_window_mean 0.321 over the last 10% of steps (-4.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.319 | 0.309 [+3.1%] | 0.611 [-47.8%] | 0.297 [+7.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.304 | 0.294 [+3.2%] | 0.590 [-48.5%] | 0.289 [+5.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.304 | 0.294 [+3.2%] | 0.600 [-49.4%] | 0.289 [+5.1%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 270: spike: one training batch at 1.79 nats against a mean of 0.494 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 2350: spike: one training batch at 1.50 nats against a mean of 0.403 before it
- step 3200: spike: one training batch at 1.32 nats against a mean of 0.365 before it
- step 3400: selection numbers at 90% of their final movement
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.303 nats
- step 5000: kept set never stops changing (final rate 0.185 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 1.64 | - | 4310 | 0 | 1.00 | 0 | 0 |
| 10 | 1.01 | 1.14 | 4310 | 0.000518 | 0.999 | 0.152 | 0.00307 |
| 20 | 0.756 | 0.846 | 4310 | 0.00135 | 0.997 | 0.372 | 0.00685 |
| 40 | 0.580 | 0.640 | 4310 | 0.00330 | 0.993 | 0.797 | 0.0121 |
| 60 | 0.539 | 0.593 | 4310 | 0.00558 | 0.989 | 1.22 | 0.0149 |
| 120 | 0.491 | 0.505 | 4310 | 0.0147 | 0.975 | 2.78 | 0.0214 |
| 220 | 0.464 | 0.485 | 4310 | 0.0273 | 0.958 | 4.67 | 0.0274 |
| 420 | 0.478 | 0.466 | 4310 | 0.0478 | 0.934 | 7.44 | 0.0363 |
| 800 | 0.437 | 0.455 | 4310 | 0.0791 | 0.905 | 10.7 | 0.0441 |
| 1450 | 0.435 | 0.422 | 4310 | 0.126 | 0.872 | 14.0 | 0.0522 |
| 2700 | 0.372 | 0.392 | 4310 | 0.192 | 0.837 | 16.8 | 0.0593 |
| 5000 | 0.304 | 0.326 | 4310 | 0.238 | 0.818 | 17.7 | 0.0618 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.465 | 0.352 | 0.183 | 0.107 | 0.164 | 2.96 | 2.43 |
| 1 | 154 | 0.450 | 0.302 | 0.248 | 0.0770 | 0.134 | 3.19 | 2.57 |
| 2 | 154 | 0.499 | 0.300 | 0.201 | 0.0726 | 0.153 | 3.30 | 2.72 |
| 3 | 154 | 0.557 | 0.251 | 0.191 | 0.0634 | 0.159 | 3.34 | 2.81 |
| 4 | 154 | 0.612 | 0.250 | 0.138 | 0.0568 | 0.181 | 3.30 | 2.86 |
| 5 | 154 | 0.617 | 0.251 | 0.132 | 0.0519 | 0.185 | 3.30 | 2.82 |
| 6 | 154 | 0.665 | 0.240 | 0.0950 | 0.0459 | 0.191 | 3.45 | 2.90 |
| 7 | 154 | 0.654 | 0.228 | 0.118 | 0.0336 | 0.192 | 3.43 | 2.93 |
| 8 | 154 | 0.657 | 0.225 | 0.118 | 0.0296 | 0.171 | 3.47 | 2.91 |
| 9 | 154 | 0.647 | 0.205 | 0.148 | 0.0271 | 0.161 | 3.35 | 2.92 |
| 10 | 154 | 0.608 | 0.187 | 0.205 | 0.0294 | 0.174 | 3.25 | 2.95 |
| 11 | 154 | 0.671 | 0.186 | 0.143 | 0.0226 | 0.185 | 3.29 | 2.95 |
| 12 | 154 | 0.667 | 0.181 | 0.152 | 0.0209 | 0.201 | 3.32 | 2.96 |
| 13 | 154 | 0.672 | 0.183 | 0.145 | 0.0183 | 0.188 | 3.33 | 3.00 |
| 14 | 154 | 0.685 | 0.169 | 0.146 | 0.0198 | 0.208 | 3.29 | 3.05 |
| 15 | 154 | 0.652 | 0.156 | 0.192 | 0.0232 | 0.236 | 3.31 | 3.14 |
| 16 | 154 | 0.729 | 0.118 | 0.153 | 0.0291 | 0.315 | 3.18 | 3.26 |
| 17 | 154 | 0.721 | 0.102 | 0.177 | 0.0199 | 0.269 | 3.35 | 3.30 |
| 18 | 154 | 0.728 | 0.0924 | 0.180 | 0.0201 | 0.300 | 3.37 | 3.37 |
| 19 | 154 | 0.723 | 0.0724 | 0.204 | 0.0252 | 0.390 | 3.35 | 3.49 |
| 20 | 154 | 0.693 | 0.0613 | 0.246 | 0.0195 | 0.372 | 3.37 | 3.55 |
| 21 | 154 | 0.672 | 0.0444 | 0.283 | 0.0164 | 0.353 | 3.24 | 3.61 |
| 22 | 154 | 0.636 | 0.0390 | 0.325 | 0.0126 | 0.254 | 3.44 | 3.56 |
| 23 | 154 | 0.654 | 0.0365 | 0.310 | 0.0116 | 0.223 | 3.57 | 3.56 |
| 24 | 154 | 0.598 | 0.0286 | 0.373 | 0.0131 | 0.254 | 3.61 | 3.61 |
| 25 | 154 | 0.624 | 0.0307 | 0.345 | 0.0161 | 0.319 | 3.67 | 3.74 |
| 26 | 154 | 0.623 | 0.0281 | 0.349 | 0.0265 | 0.436 | 3.49 | 3.85 |
| 27 | 154 | 0.422 | 0.0118 | 0.566 | 0.0353 | 0.287 | 2.74 | 3.66 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
