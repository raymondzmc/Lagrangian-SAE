# Digest: il06-joint-cut-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: c9a150c41a
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: 128 neurons a layer on average (K = 3,584) in place of 64
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

The second count the definition of done names. At 128 a layer the old joint arm is 10.1% below the baseline at seed 42; at 154 a layer (round 2, old text) the cut-off thresholds were 13.0% below where the old arm was 4.0%.

**Predictions**

- at seed 42: 15% or more below the baseline (0.3339), under 0.2838; the old joint arm is at 0.3001
- the gain over the old joint arm is larger at 128 than at 64 (it grew from 64 to 154 a layer in what has been seen)
- the count ends within 1% of K

## c. Health flags

- reached the count: no (active_count 3541 against K 3584, -1.2%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.46% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.279 against train_kl_window_mean 0.290 over the last 10% of steps (-3.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.290 | 0.334 [-13.2%] | - | 0.300 [-3.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.274 | 0.318 [-13.9%] | - | 0.286 [-4.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.277 | 0.318 [-12.9%] | - | 0.286 [-2.9%] |
| active_count, final step (neurons per token; nearer K is better) | 3541 | 3584 | - | 3579 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.44 nats against a mean of 0.460 before it
- step 900: selection numbers at 90% of their final movement
- step 1600: spike: one training batch at 1.12 nats against a mean of 0.403 before it
- step 1750: output_share_from_bypass at 90% of its final value
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 0.885 nats against a mean of 0.336 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.275 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.194 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 | 0 |
| 10 | 1.47 | 1.22 | 4280 | 0.271 | 0.000881 | 0.722 | 0.164 | 0.00317 |
| 20 | 0.826 | 0.888 | 4310 | 0.522 | 0.00225 | 0.725 | 0.389 | 0.00697 |
| 40 | 0.554 | 0.610 | 4400 | 0.976 | 0.00567 | 0.728 | 0.799 | 0.0119 |
| 60 | 0.494 | 0.517 | 4340 | 1.42 | 0.0127 | 0.730 | 1.19 | 0.0143 |
| 120 | 0.476 | 0.503 | 3770 | 2.19 | 0.0874 | 0.738 | 2.73 | 0.0213 |
| 220 | 0.476 | 0.484 | 3470 | 2.00 | 0.142 | 0.724 | 4.57 | 0.0281 |
| 420 | 0.522 | 0.512 | 3430 | 1.79 | 0.223 | 0.720 | 7.94 | 0.0397 |
| 800 | 0.418 | 0.460 | 3500 | 0.999 | 0.236 | 0.704 | 10.4 | 0.0435 |
| 1450 | 0.400 | 0.413 | 3540 | 0.246 | 0.270 | 0.684 | 13.4 | 0.0507 |
| 2700 | 0.349 | 0.362 | 3600 | 0.126 | 0.282 | 0.660 | 16.1 | 0.0570 |
| 5000 | 0.277 | 0.290 | 3540 | 0 | 0.270 | 0.633 | 16.8 | 0.0593 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 115 | 0.492 | 0.311 | 0.197 | 0.0845 | 0.143 | 2.45 | 2.00 |
| 1 | 92.3 | 0.448 | 0.294 | 0.257 | 0.0711 | 0.243 | 3.06 | 2.46 |
| 2 | 84.7 | 0.474 | 0.294 | 0.232 | 0.0689 | 0.265 | 3.23 | 2.62 |
| 3 | 78.6 | 0.543 | 0.253 | 0.204 | 0.0600 | 0.283 | 3.19 | 2.71 |
| 4 | 80.7 | 0.606 | 0.250 | 0.144 | 0.0635 | 0.309 | 3.19 | 2.76 |
| 5 | 91.1 | 0.606 | 0.252 | 0.142 | 0.0583 | 0.297 | 3.20 | 2.73 |
| 6 | 92.1 | 0.654 | 0.246 | 0.100 | 0.0528 | 0.315 | 3.36 | 2.81 |
| 7 | 79.9 | 0.642 | 0.232 | 0.126 | 0.0395 | 0.327 | 3.26 | 2.84 |
| 8 | 82.1 | 0.643 | 0.230 | 0.127 | 0.0348 | 0.336 | 3.38 | 2.84 |
| 9 | 85.1 | 0.631 | 0.213 | 0.157 | 0.0327 | 0.294 | 3.25 | 2.86 |
| 10 | 97.9 | 0.588 | 0.193 | 0.219 | 0.0333 | 0.239 | 3.19 | 2.92 |
| 11 | 95.4 | 0.647 | 0.197 | 0.156 | 0.0293 | 0.238 | 3.26 | 2.93 |
| 12 | 96.4 | 0.638 | 0.195 | 0.167 | 0.0267 | 0.247 | 3.29 | 2.94 |
| 13 | 93.7 | 0.650 | 0.192 | 0.158 | 0.0225 | 0.284 | 3.32 | 3.00 |
| 14 | 109 | 0.667 | 0.177 | 0.156 | 0.0239 | 0.269 | 3.29 | 3.05 |
| 15 | 114 | 0.632 | 0.164 | 0.204 | 0.0289 | 0.236 | 3.24 | 3.12 |
| 16 | 176 | 0.732 | 0.115 | 0.154 | 0.0294 | 0.171 | 3.15 | 3.21 |
| 17 | 137 | 0.718 | 0.103 | 0.178 | 0.0229 | 0.210 | 3.32 | 3.28 |
| 18 | 155 | 0.728 | 0.0953 | 0.177 | 0.0221 | 0.192 | 3.34 | 3.41 |
| 19 | 196 | 0.735 | 0.0713 | 0.194 | 0.0225 | 0.211 | 3.23 | 3.49 |
| 20 | 181 | 0.704 | 0.0595 | 0.236 | 0.0180 | 0.182 | 3.19 | 3.49 |
| 21 | 175 | 0.687 | 0.0423 | 0.270 | 0.0153 | 0.189 | 3.12 | 3.45 |
| 22 | 156 | 0.648 | 0.0371 | 0.315 | 0.0105 | 0.317 | 3.15 | 3.38 |
| 23 | 152 | 0.667 | 0.0342 | 0.298 | 0.00907 | 0.437 | 3.25 | 3.34 |
| 24 | 163 | 0.616 | 0.0268 | 0.357 | 0.00859 | 0.446 | 3.25 | 3.36 |
| 25 | 184 | 0.636 | 0.0279 | 0.336 | 0.00875 | 0.384 | 3.27 | 3.44 |
| 26 | 217 | 0.643 | 0.0254 | 0.332 | 0.0140 | 0.224 | 3.11 | 3.52 |
| 27 | 161 | 0.433 | 0.0112 | 0.556 | 0.0305 | 0.276 | 2.39 | 3.41 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
