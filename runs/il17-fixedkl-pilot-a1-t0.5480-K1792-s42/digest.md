# Digest: il17-fixedkl-pilot-a1-t0.5480-K1792-s42

## a. Header

- run: il17-fixedkl-pilot-a1-t0.5480-K1792-s42
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 67e03ba87e
- model: Qwen/Qwen3-1.7B; K = nan neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller on Qwen3-1.7B at the 64-a-layer target (0.548, the tuned top-k validation KL there), thresholds starting from 64 a layer, the frozen form otherwise (correction at 3e-5)
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - objective.terms: [{'count': 'active', 'target': 0.4277, 'sense': 'lower', ... -> [{'count': 'active', 'target': 0.548, 'sense': 'lower', '...
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

The controller that passed on Qwen3-0.6B (attempt 1) needs no change on Qwen3-1.7B: KL and the price per neuron are on
the same scales.

**Predictions**

- pass: validation KL within 2% of 0.548 (0.5370 to 0.5590) and the count within 10% of step 2's 46.0 a layer (41.4 to 50.6)
- the count rises above its start early and comes down, as on Qwen3-0.6B; with 5,000 steps of 4 contexts (half the tokens of Qwen3-0.6B) it may still be falling at the end and end above the window

## c. Health flags

- reached the count: no (active_count 1245 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.15% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.524 against train_kl_window_mean 0.551 over the last 10% of steps (-5.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.547 | 0.548 [-0.1%] | - | 0.473 [+15.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 7.66 | 0.510 [+1402.1%] | - | 0.436 [+1659.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.516 | 0.510 [+1.2%] | - | 0.437 [+18.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1245 | 1792 | - | 1762 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: best validation_kl on the probe batch: 0.460 nats
- step 2600: re-mixing matrix at 90% of its final change
- step 2850: bypass matrix at 90% of its final norm
- step 3050: output_share_from_bypass at 90% of its final value
- step 3600: correction_update_to_weight_ratio under 1e-4 from here on
- step 3950: selection numbers at 90% of their final movement
- step 4750: spike: one training batch at 2.36 nats against a mean of 0.552 before it
- step 4900: multiplier within 1% of its final value (0.000425) from here on
- step 5000: kept set never stops changing (final rate 0.300 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | - | 0 | 0.0178 | 0 | 0 |
| 10 | 4.24 | 4.84 | 1640 | 0 | 0.000733 | 0.0171 | 0.0834 | 0.000559 |
| 20 | 3.18 | 3.54 | 2070 | 0 | 0.00210 | 0.0135 | 0.215 | 0.00138 |
| 40 | 1.65 | 1.89 | 2770 | 0 | 0.00609 | 0.0101 | 0.506 | 0.00287 |
| 60 | 1.04 | 1.29 | 2990 | 0 | 0.0106 | 0.00938 | 0.734 | 0.00381 |
| 120 | 0.689 | 0.733 | 3390 | 0 | 0.0232 | 0.00825 | 1.31 | 0.00497 |
| 220 | 0.586 | 0.666 | 3590 | 0 | 0.0382 | 0.00779 | 1.99 | 0.00569 |
| 420 | 0.489 | 0.543 | 3840 | 1.71e-06 | 0.0608 | 0.00728 | 2.99 | 0.00660 |
| 800 | 0.461 | 0.494 | 3290 | 0.000224 | 0.0810 | 0.00851 | 4.45 | 0.00793 |
| 1450 | 0.547 | 0.570 | 1900 | 0.000337 | 0.270 | 0.0147 | 6.44 | 0.0110 |
| 2700 | 0.501 | 0.527 | 1680 | 0.000106 | 0.374 | 0.0167 | 8.61 | 0.0134 |
| 5000 | 0.516 | 0.546 | 1250 | 0.000425 | 0.495 | 0.0225 | 9.42 | 0.0154 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 33.5 | 0.608 | 0.127 | 0.266 | 0.0813 | 0.294 | 0.527 | 0.489 |
| 1 | 28.6 | 0.433 | 0.147 | 0.421 | 0.0491 | 0.350 | 0.941 | 0.933 |
| 2 | 30.5 | 0.578 | 0.158 | 0.264 | 0.0601 | 0.478 | 1.40 | 1.17 |
| 3 | 29.2 | 0.509 | 0.122 | 0.370 | 0.0612 | 0.504 | 1.44 | 1.27 |
| 4 | 34.0 | 0.648 | 0.132 | 0.220 | 0.0631 | 0.567 | 1.60 | 1.23 |
| 5 | 43.3 | 0.707 | 0.123 | 0.169 | 0.0652 | 0.535 | 1.48 | 1.21 |
| 6 | 45.5 | 0.739 | 0.117 | 0.144 | 0.0611 | 0.578 | 1.60 | 1.26 |
| 7 | 34.9 | 0.716 | 0.119 | 0.165 | 0.0490 | 0.577 | 1.57 | 1.30 |
| 8 | 38.2 | 0.740 | 0.108 | 0.153 | 0.0461 | 0.569 | 1.63 | 1.31 |
| 9 | 31.5 | 0.684 | 0.0950 | 0.221 | 0.0465 | 0.447 | 1.52 | 1.35 |
| 10 | 31.9 | 0.567 | 0.0780 | 0.354 | 0.0480 | 0.396 | 1.53 | 1.41 |
| 11 | 25.8 | 0.671 | 0.0960 | 0.233 | 0.0440 | 0.398 | 1.48 | 1.44 |
| 12 | 23.8 | 0.689 | 0.101 | 0.209 | 0.0354 | 0.410 | 1.49 | 1.45 |
| 13 | 24.2 | 0.693 | 0.0967 | 0.210 | 0.0323 | 0.445 | 1.52 | 1.49 |
| 14 | 28.0 | 0.722 | 0.0879 | 0.190 | 0.0293 | 0.439 | 1.62 | 1.54 |
| 15 | 29.0 | 0.674 | 0.0843 | 0.242 | 0.0296 | 0.408 | 1.67 | 1.71 |
| 16 | 50.9 | 0.778 | 0.0482 | 0.174 | 0.0586 | 0.253 | 2.01 | 1.86 |
| 17 | 42.7 | 0.714 | 0.0347 | 0.251 | 0.0267 | 0.375 | 2.05 | 1.82 |
| 18 | 47.0 | 0.720 | 0.0303 | 0.250 | 0.0260 | 0.357 | 2.01 | 1.90 |
| 19 | 49.6 | 0.730 | 0.0210 | 0.249 | 0.0280 | 0.264 | 2.06 | 1.94 |
| 20 | 52.0 | 0.664 | 0.0170 | 0.319 | 0.0211 | 0.363 | 2.25 | 2.27 |
| 21 | 55.0 | 0.670 | 0.0132 | 0.317 | 0.0167 | 0.444 | 2.29 | 2.30 |
| 22 | 62.1 | 0.629 | 0.0111 | 0.360 | 0.0114 | 0.707 | 2.33 | 2.39 |
| 23 | 70.0 | 0.635 | 0.0101 | 0.355 | 0.00856 | 0.940 | 2.38 | 2.35 |
| 24 | 74.8 | 0.549 | 0.00717 | 0.444 | 0.00953 | 0.948 | 2.24 | 2.34 |
| 25 | 81.3 | 0.547 | 0.00592 | 0.447 | 0.0121 | 0.907 | 2.26 | 2.38 |
| 26 | 83.0 | 0.424 | 0.00404 | 0.571 | 0.0168 | 0.678 | 2.09 | 2.39 |
| 27 | 65.0 | 0.329 | 0.00137 | 0.669 | 0.0269 | 0.228 | 1.35 | 2.24 |

## h. Anomalies

- the mask needs a scale of 24.7 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.503
- validation_kl ends +12.2% above its best (step 850)
