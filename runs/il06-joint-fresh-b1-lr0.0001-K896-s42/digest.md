# Digest: il06-joint-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il06-joint-fresh-b1-lr0.0001-K896-s42
- parent: il06-joint-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 32 neurons a layer on average (K = 896) in place of 64; thresholds at 0.1, the correction at 1e-4
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 896.0, 'sense': 'upper', '...
  - trainable.mask.initial_active: 1792.0 -> 896.0

## b. Hypothesis and predictions

**Hypothesis**

Reference: the joint arm at 32 a layer.

**Predictions**

- not above il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- at 32 a layer the lead is at least the 64-a-layer one; at 256 it is smaller (the 5% result)

## c. Health flags

- reached the count: yes (active_count 891.5 against K 896.0, -0.5%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.88% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.470 against train_kl_window_mean 0.468 over the last 10% of steps (+0.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.468 | 0.548 [-14.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.464 | 0.529 [-12.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.467 | 0.529 [-11.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 891.5 | 896.0 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.93 nats against a mean of 0.749 before it
- step 1600: spike: one training batch at 1.25 nats against a mean of 0.613 before it
- step 1750: selection numbers at 90% of their final movement
- step 2100: output_share_from_bypass at 90% of its final value
- step 2350: spike: one training batch at 1.37 nats against a mean of 0.583 before it
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.464 nats
- step 4950: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.0388) from here on
- step 5000: kept set never stops changing (final rate 0.226 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.51 | - | 1450 | - | 0 | 0.146 | 0 | 0 |
| 10 | 4.65 | 4.75 | 3200 | 2.54 | 0.00418 | 0.126 | 0.154 | 0.00443 |
| 20 | 3.07 | 3.12 | 2780 | 4.83 | 0.0189 | 0.149 | 0.388 | 0.0103 |
| 40 | 1.53 | 1.62 | 2100 | 7.52 | 0.100 | 0.191 | 0.841 | 0.0181 |
| 60 | 1.25 | 1.26 | 1440 | 8.60 | 0.234 | 0.231 | 1.23 | 0.0227 |
| 120 | 1.13 | 1.19 | 851 | 8.53 | 0.513 | 0.270 | 2.59 | 0.0343 |
| 220 | 0.986 | 0.966 | 826 | 7.36 | 0.538 | 0.276 | 4.08 | 0.0397 |
| 420 | 0.813 | 0.797 | 842 | 5.81 | 0.596 | 0.297 | 5.96 | 0.0458 |
| 800 | 0.715 | 0.749 | 824 | 3.19 | 0.733 | 0.317 | 8.80 | 0.0557 |
| 1450 | 0.631 | 0.638 | 870 | 0.395 | 0.850 | 0.330 | 12.1 | 0.0646 |
| 2700 | 0.544 | 0.561 | 883 | 0.200 | 0.971 | 0.339 | 15.5 | 0.0737 |
| 5000 | 0.467 | 0.471 | 892 | 0.0388 | 0.988 | 0.336 | 16.7 | 0.0782 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 21.9 | 0.476 | 0.289 | 0.235 | 0.0912 | 0.384 | 1.52 | 1.33 |
| 1 | 16.6 | 0.397 | 0.292 | 0.310 | 0.0800 | 0.716 | 2.31 | 1.90 |
| 2 | 14.4 | 0.398 | 0.321 | 0.281 | 0.0907 | 0.735 | 2.67 | 2.25 |
| 3 | 14.0 | 0.490 | 0.268 | 0.241 | 0.0798 | 0.803 | 2.95 | 2.36 |
| 4 | 16.2 | 0.569 | 0.261 | 0.169 | 0.0770 | 0.840 | 3.09 | 2.36 |
| 5 | 17.9 | 0.550 | 0.270 | 0.180 | 0.0699 | 0.819 | 2.99 | 2.29 |
| 6 | 19.8 | 0.612 | 0.262 | 0.126 | 0.0674 | 0.794 | 3.18 | 2.35 |
| 7 | 16.9 | 0.590 | 0.254 | 0.155 | 0.0506 | 0.775 | 3.07 | 2.39 |
| 8 | 16.6 | 0.579 | 0.259 | 0.161 | 0.0454 | 0.699 | 3.07 | 2.37 |
| 9 | 15.7 | 0.545 | 0.248 | 0.207 | 0.0439 | 0.646 | 2.87 | 2.47 |
| 10 | 15.7 | 0.478 | 0.233 | 0.289 | 0.0469 | 0.694 | 2.74 | 2.60 |
| 11 | 14.6 | 0.481 | 0.280 | 0.239 | 0.0384 | 0.720 | 2.77 | 2.66 |
| 12 | 13.6 | 0.488 | 0.284 | 0.228 | 0.0352 | 0.699 | 2.70 | 2.66 |
| 13 | 13.0 | 0.499 | 0.269 | 0.232 | 0.0306 | 0.718 | 2.70 | 2.76 |
| 14 | 15.8 | 0.520 | 0.256 | 0.224 | 0.0320 | 0.742 | 2.78 | 2.81 |
| 15 | 16.6 | 0.487 | 0.232 | 0.281 | 0.0386 | 0.781 | 2.82 | 3.03 |
| 16 | 29.6 | 0.592 | 0.175 | 0.233 | 0.0564 | 0.829 | 3.08 | 3.17 |
| 17 | 30.2 | 0.647 | 0.126 | 0.227 | 0.0376 | 0.979 | 3.54 | 3.29 |
| 18 | 37.7 | 0.645 | 0.125 | 0.230 | 0.0387 | 1.12 | 3.64 | 3.70 |
| 19 | 50.7 | 0.657 | 0.0975 | 0.245 | 0.0452 | 1.21 | 3.56 | 3.98 |
| 20 | 53.8 | 0.631 | 0.0840 | 0.285 | 0.0372 | 1.39 | 3.79 | 4.17 |
| 21 | 55.1 | 0.621 | 0.0624 | 0.317 | 0.0339 | 1.76 | 3.76 | 4.31 |
| 22 | 49.5 | 0.578 | 0.0570 | 0.365 | 0.0257 | 2.16 | 3.80 | 4.32 |
| 23 | 49.0 | 0.590 | 0.0544 | 0.355 | 0.0216 | 2.61 | 3.89 | 4.32 |
| 24 | 54.3 | 0.533 | 0.0440 | 0.423 | 0.0204 | 2.68 | 3.79 | 4.41 |
| 25 | 61.6 | 0.529 | 0.0454 | 0.426 | 0.0227 | 2.41 | 3.82 | 4.62 |
| 26 | 89.1 | 0.565 | 0.0380 | 0.397 | 0.0298 | 2.08 | 3.72 | 4.85 |
| 27 | 71.6 | 0.352 | 0.0173 | 0.631 | 0.0529 | 2.29 | 2.65 | 4.84 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
