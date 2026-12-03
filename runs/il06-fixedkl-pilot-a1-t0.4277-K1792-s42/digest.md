# Digest: il06-fixedkl-pilot-a1-t0.4277-K1792-s42

## a. Header

- run: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K1792-s42
- git commit: ef0405c192
- model: Qwen/Qwen3-0.6B; K = nan neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the constraint turned round (step 6): no count target; each kept neuron costs coef per token, coef raised while the running average of the batch KL (momentum 0.95) is under 0.4277 and lowered while over, by 1.25e-5 per nat a step, from 5e-5, never below 0; scored at the gate it trains with
- config diff from the parent:
  - eval.matched.contexts: 400 -> (absent)
  - eval.matched.split: val -> (absent)
  - eval.matched.target_l0: 1792.0 -> (absent)
  - eval.matched.tolerance: 0.001 -> (absent)
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 0.4277, 'sense': 'lower', ...
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.loss: (absent) -> kl

## b. Hypothesis and predictions

**Hypothesis**

With the KL as the constraint, the frozen form should find on its own the count at which it meets the comparator's
KL; step 2 puts that at 39.5 neurons a layer (1,106 a token) on the three-seed test curve.

**Predictions**

- pass (validation KL 0.419 to 0.436 and 35.5 to 43.4 neurons a layer): unlikely on the first attempt. Early in
  training the KL is far above the target (2.8 nats at step 0), so the multiplier sits at 0 and the count rises
  above its start (64 a layer); the multiplier then grows only once the KL falls under the target, late, so the run
  ends with the KL under the target and the count above 43 a layer.
- the multiplier is at 0 for the first 1,000 steps at least
- the count still falling at the end

## c. Health flags

- reached the count: no (active_count 1152 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.24% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.416 against train_kl_window_mean 0.419 over the last 10% of steps (-0.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.426 | 0.428 [-0.4%] | - | 0.361 [+18.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 5.83 | 0.415 [+1306.8%] | - | 0.358 [+1528.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.418 | 0.415 [+0.8%] | - | 0.352 [+18.9%] |
| active_count, final step (neurons per token; nearer K is better) | 1152 | 1792 | - | 1787 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 750: spike: one training batch at 1.37 nats against a mean of 0.436 before it
- step 1000: best validation_kl on the probe batch: 0.370 nats
- step 1200: spike: one training batch at 1.25 nats against a mean of 0.404 before it
- step 1350: spike: one training batch at 0.960 nats against a mean of 0.433 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 3000: output_share_from_bypass at 90% of its final value
- step 4350: selection numbers at 90% of their final movement
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: multiplier within 1% of its final value (0.000362) from here on
- step 5000: kept set never stops changing (final rate 0.242 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.0139 | 0 | 0 |
| 10 | 2.28 | 2.06 | 2450 | 0 | 0.000964 | 0.0114 | 0.172 | 0.00363 |
| 20 | 1.57 | 1.39 | 2500 | 0 | 0.00256 | 0.0112 | 0.422 | 0.00834 |
| 40 | 0.812 | 0.859 | 2580 | 0 | 0.00623 | 0.0108 | 0.861 | 0.0142 |
| 60 | 0.672 | 0.705 | 2570 | 0 | 0.0102 | 0.0109 | 1.23 | 0.0168 |
| 120 | 0.583 | 0.593 | 2770 | 0 | 0.0266 | 0.0101 | 2.60 | 0.0218 |
| 220 | 0.525 | 0.522 | 3000 | 0 | 0.0521 | 0.00935 | 4.26 | 0.0268 |
| 420 | 0.465 | 0.481 | 3740 | 0 | 0.0995 | 0.00749 | 6.90 | 0.0337 |
| 800 | 0.379 | 0.461 | 4820 | 0 | 0.175 | 0.00581 | 9.81 | 0.0390 |
| 1450 | 0.418 | 0.428 | 3510 | 5.64e-05 | 0.128 | 0.00797 | 13.6 | 0.0484 |
| 2700 | 0.406 | 0.424 | 1960 | 0.000103 | 0.239 | 0.0143 | 16.2 | 0.0590 |
| 5000 | 0.418 | 0.425 | 1150 | 0.000362 | 0.423 | 0.0243 | 17.2 | 0.0672 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 41.3 | 0.472 | 0.319 | 0.208 | 0.0919 | 0.207 | 2.43 | 1.89 |
| 1 | 27.9 | 0.412 | 0.314 | 0.274 | 0.0796 | 0.426 | 3.01 | 2.38 |
| 2 | 27.8 | 0.433 | 0.319 | 0.248 | 0.0857 | 0.464 | 3.28 | 2.62 |
| 3 | 27.0 | 0.519 | 0.265 | 0.215 | 0.0719 | 0.474 | 3.35 | 2.68 |
| 4 | 29.0 | 0.583 | 0.265 | 0.153 | 0.0735 | 0.537 | 3.29 | 2.73 |
| 5 | 33.4 | 0.580 | 0.267 | 0.153 | 0.0681 | 0.515 | 3.23 | 2.69 |
| 6 | 35.3 | 0.636 | 0.257 | 0.108 | 0.0634 | 0.542 | 3.40 | 2.75 |
| 7 | 30.6 | 0.617 | 0.246 | 0.137 | 0.0476 | 0.545 | 3.34 | 2.78 |
| 8 | 29.6 | 0.613 | 0.248 | 0.139 | 0.0436 | 0.532 | 3.39 | 2.77 |
| 9 | 25.8 | 0.590 | 0.231 | 0.178 | 0.0422 | 0.424 | 3.22 | 2.80 |
| 10 | 25.0 | 0.521 | 0.219 | 0.260 | 0.0453 | 0.365 | 3.16 | 2.88 |
| 11 | 20.7 | 0.557 | 0.245 | 0.197 | 0.0386 | 0.367 | 3.24 | 2.92 |
| 12 | 19.1 | 0.545 | 0.245 | 0.210 | 0.0359 | 0.383 | 3.27 | 2.95 |
| 13 | 19.5 | 0.564 | 0.238 | 0.198 | 0.0300 | 0.442 | 3.29 | 3.03 |
| 14 | 22.1 | 0.581 | 0.223 | 0.196 | 0.0320 | 0.425 | 3.29 | 3.08 |
| 15 | 24.0 | 0.552 | 0.201 | 0.247 | 0.0393 | 0.382 | 3.30 | 3.19 |
| 16 | 39.6 | 0.667 | 0.143 | 0.190 | 0.0567 | 0.231 | 3.24 | 3.32 |
| 17 | 38.5 | 0.681 | 0.116 | 0.203 | 0.0353 | 0.326 | 3.45 | 3.37 |
| 18 | 43.1 | 0.681 | 0.112 | 0.207 | 0.0369 | 0.272 | 3.47 | 3.51 |
| 19 | 49.9 | 0.685 | 0.0861 | 0.229 | 0.0438 | 0.211 | 3.36 | 3.62 |
| 20 | 54.4 | 0.660 | 0.0699 | 0.270 | 0.0345 | 0.227 | 3.32 | 3.64 |
| 21 | 54.9 | 0.647 | 0.0511 | 0.302 | 0.0299 | 0.229 | 3.27 | 3.65 |
| 22 | 59.6 | 0.613 | 0.0455 | 0.341 | 0.0207 | 0.472 | 3.30 | 3.59 |
| 23 | 64.7 | 0.639 | 0.0415 | 0.320 | 0.0166 | 0.642 | 3.39 | 3.53 |
| 24 | 71.3 | 0.582 | 0.0321 | 0.386 | 0.0150 | 0.730 | 3.39 | 3.54 |
| 25 | 81.6 | 0.596 | 0.0332 | 0.371 | 0.0156 | 0.733 | 3.41 | 3.61 |
| 26 | 87.2 | 0.601 | 0.0300 | 0.369 | 0.0250 | 0.469 | 3.24 | 3.70 |
| 27 | 69.2 | 0.410 | 0.0122 | 0.578 | 0.0353 | 0.277 | 2.42 | 3.62 |

## h. Anomalies

- the mask needs a scale of 57.6 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.500
- validation_kl ends +13.0% above its best (step 1000)
