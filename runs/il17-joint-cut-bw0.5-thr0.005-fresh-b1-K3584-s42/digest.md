# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 0.0001
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 3461 against K 3584, -3.4%)
- NaN or spike: yes (0 non-finite values, 23 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.03% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.383 against train_kl_window_mean 0.421 over the last 10% of steps (-9.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.413 | 0.405 [+2.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.387 | 0.380 [+1.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.384 | 0.380 [+0.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3461 | 3584 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 700: selection numbers at 90% of their final movement
- step 1550: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 1.96 nats against a mean of 0.554 before it
- step 1700: spike: one training batch at 2.07 nats against a mean of 0.578 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 2150: spike: one training batch at 2.67 nats against a mean of 0.579 before it
- step 4900: best validation_kl on the probe batch: 0.374 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0299) from here on
- step 5000: kept set never stops changing (final rate 0.252 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000122)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.735 | 0 | 0 |
| 10 | 1.35 | 2.22 | 4720 | 0.398 | 0.000837 | 0.667 | 0.274 | 0.00142 |
| 20 | 0.854 | 1.07 | 5260 | 1.14 | 0.00213 | 0.626 | 0.628 | 0.00272 |
| 40 | 0.554 | 0.645 | 5850 | 2.47 | 0.00642 | 0.580 | 1.27 | 0.00457 |
| 60 | 0.500 | 0.613 | 5730 | 3.70 | 0.0205 | 0.592 | 1.87 | 0.00538 |
| 120 | 0.490 | 0.508 | 4590 | 6.23 | 0.153 | 0.661 | 4.27 | 0.00766 |
| 220 | 0.524 | 0.588 | 3440 | 6.70 | 0.363 | 0.665 | 7.48 | 0.0105 |
| 420 | 0.585 | 0.617 | 3290 | 5.92 | 0.425 | 0.666 | 11.8 | 0.0139 |
| 800 | 0.504 | 0.593 | 3430 | 4.23 | 0.500 | 0.662 | 17.9 | 0.0168 |
| 1450 | 0.518 | 0.565 | 3440 | 1.39 | 0.538 | 0.664 | 24.2 | 0.0202 |
| 2700 | 0.530 | 0.563 | 3550 | 0.211 | 0.556 | 0.665 | 30.9 | 0.0242 |
| 5000 | 0.384 | 0.412 | 3460 | 0.0299 | 0.535 | 0.636 | 32.0 | 0.0238 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 72.1 | 0.487 | 0.313 | 0.200 | 0.0803 | 0.269 | 4.05 | 3.91 |
| 1 | 87.2 | 0.449 | 0.265 | 0.286 | 0.0602 | 0.411 | 5.61 | 4.50 |
| 2 | 82.2 | 0.558 | 0.265 | 0.177 | 0.0698 | 0.512 | 5.79 | 4.49 |
| 3 | 78.3 | 0.527 | 0.210 | 0.263 | 0.0717 | 0.543 | 5.55 | 4.61 |
| 4 | 80.3 | 0.632 | 0.213 | 0.155 | 0.0637 | 0.559 | 5.69 | 4.64 |
| 5 | 105 | 0.679 | 0.199 | 0.121 | 0.0585 | 0.540 | 5.55 | 4.63 |
| 6 | 114 | 0.707 | 0.188 | 0.105 | 0.0568 | 0.564 | 5.93 | 4.76 |
| 7 | 85.8 | 0.686 | 0.190 | 0.123 | 0.0496 | 0.570 | 5.85 | 4.87 |
| 8 | 96.7 | 0.706 | 0.178 | 0.116 | 0.0433 | 0.577 | 6.07 | 4.90 |
| 9 | 93.9 | 0.679 | 0.155 | 0.166 | 0.0435 | 0.503 | 5.86 | 5.02 |
| 10 | 102 | 0.622 | 0.119 | 0.259 | 0.0412 | 0.457 | 5.95 | 5.14 |
| 11 | 96.4 | 0.717 | 0.130 | 0.153 | 0.0391 | 0.454 | 5.87 | 5.22 |
| 12 | 95.0 | 0.733 | 0.132 | 0.134 | 0.0349 | 0.466 | 5.98 | 5.34 |
| 13 | 97.0 | 0.734 | 0.130 | 0.136 | 0.0294 | 0.511 | 6.17 | 5.43 |
| 14 | 108 | 0.759 | 0.116 | 0.125 | 0.0270 | 0.502 | 5.90 | 5.54 |
| 15 | 111 | 0.730 | 0.104 | 0.165 | 0.0285 | 0.461 | 6.00 | 5.73 |
| 16 | 158 | 0.806 | 0.0626 | 0.132 | 0.0415 | 0.303 | 6.20 | 5.86 |
| 17 | 124 | 0.766 | 0.0509 | 0.183 | 0.0236 | 0.440 | 6.29 | 5.88 |
| 18 | 135 | 0.778 | 0.0422 | 0.180 | 0.0223 | 0.429 | 6.25 | 5.96 |
| 19 | 143 | 0.794 | 0.0287 | 0.177 | 0.0248 | 0.337 | 6.18 | 6.04 |
| 20 | 139 | 0.742 | 0.0224 | 0.236 | 0.0195 | 0.461 | 6.48 | 6.49 |
| 21 | 152 | 0.745 | 0.0174 | 0.238 | 0.0146 | 0.555 | 6.63 | 6.55 |
| 22 | 167 | 0.710 | 0.0146 | 0.275 | 0.0119 | 0.766 | 6.72 | 6.66 |
| 23 | 180 | 0.703 | 0.0141 | 0.283 | 0.00820 | 0.894 | 6.91 | 6.67 |
| 24 | 187 | 0.624 | 0.0103 | 0.366 | 0.00894 | 0.890 | 6.77 | 6.69 |
| 25 | 205 | 0.620 | 0.00961 | 0.371 | 0.0114 | 0.838 | 6.84 | 6.77 |
| 26 | 204 | 0.475 | 0.00840 | 0.517 | 0.0319 | 0.692 | 6.44 | 6.77 |
| 27 | 161 | 0.440 | 0.00426 | 0.556 | 0.118 | 0.470 | 4.95 | 6.48 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
