# Digest: il17-fixedkl-pilot-a1-t0.4049-K3584-s42

## a. Header

- run: il17-fixedkl-pilot-a1-t0.4049-K3584-s42
- parent: il06-fixedkl-pilot-a1-t0.4277-K1792-s42
- git commit: 67e03ba87e (modified tree)
- model: Qwen/Qwen3-1.7B; K = nan neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: attempt 1's controller on Qwen3-1.7B at the 128-a-layer target (0.4049, the tuned top-k validation KL there), thresholds starting from 128 a layer, the frozen form otherwise (correction at 3e-5)
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - objective.terms: [{'count': 'active', 'target': 0.4277, 'sense': 'lower', ... -> [{'count': 'active', 'target': 0.4049, 'sense': 'lower', ...
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - ... and 2 more keys

## b. Hypothesis and predictions

**Hypothesis**

The controller that passed on Qwen3-0.6B (attempt 1) needs no change on Qwen3-1.7B: KL and the price per neuron are on
the same scales.

**Predictions**

- pass: validation KL within 2% of 0.4049 (0.3968 to 0.4130) and the count within 10% of step 2's 94.5 a layer (85.0 to 104.0)
- the count rises above its start early and comes down, as on Qwen3-0.6B; with 5,000 steps of 4 contexts (half the tokens of Qwen3-0.6B) it may still be falling at the end and end above the window

## c. Health flags

- reached the count: no (active_count 2477 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.16% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.375 against train_kl_window_mean 0.410 over the last 10% of steps (-8.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.409 | 0.405 [+0.9%] | - | 0.349 [+17.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.71 | 0.380 [+1665.0%] | - | 0.314 [+2037.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.372 | 0.380 [-2.0%] | - | 0.311 [+19.6%] |
| active_count, final step (neurons per token; nearer K is better) | 2477 | 3584 | - | 3537 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: best validation_kl on the probe batch: 0.339 nats
- step 1050: spike: one training batch at 0.877 nats against a mean of 0.393 before it
- step 1500: spike: one training batch at 1.27 nats against a mean of 0.424 before it
- step 2400: re-mixing matrix at 90% of its final change
- step 2550: bypass matrix at 90% of its final norm
- step 2900: output_share_from_bypass at 90% of its final value
- step 3000: spike: one training batch at 0.949 nats against a mean of 0.407 before it
- step 3750: correction_update_to_weight_ratio under 1e-4 from here on
- step 3800: selection numbers at 90% of their final movement
- step 5000: multiplier within 1% of its final value (0.000119) from here on
- step 5000: kept set never stops changing (final rate 0.273 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.00839 | 0 | 0 |
| 10 | 2.04 | 2.58 | 3760 | 0 | 0.000864 | 0.00745 | 0.0899 | 0.000566 |
| 20 | 1.35 | 1.75 | 4670 | 0 | 0.00239 | 0.00599 | 0.256 | 0.00146 |
| 40 | 0.774 | 0.975 | 5040 | 0 | 0.00599 | 0.00555 | 0.539 | 0.00263 |
| 60 | 0.618 | 0.779 | 5350 | 0 | 0.00963 | 0.00524 | 0.799 | 0.00349 |
| 120 | 0.483 | 0.498 | 5710 | 0 | 0.0215 | 0.00490 | 1.55 | 0.00477 |
| 220 | 0.415 | 0.482 | 6050 | 0 | 0.0366 | 0.00462 | 2.40 | 0.00568 |
| 420 | 0.395 | 0.416 | 6380 | 0 | 0.0599 | 0.00439 | 3.65 | 0.00677 |
| 800 | 0.350 | 0.386 | 5620 | 0.000107 | 0.0803 | 0.00499 | 5.40 | 0.00823 |
| 1450 | 0.406 | 0.424 | 3640 | 9.11e-05 | 0.256 | 0.00770 | 7.60 | 0.0109 |
| 2700 | 0.352 | 0.381 | 3500 | 0.000114 | 0.299 | 0.00799 | 9.69 | 0.0125 |
| 5000 | 0.372 | 0.409 | 2480 | 0.000119 | 0.482 | 0.0113 | 10.4 | 0.0140 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 64.9 | 0.616 | 0.129 | 0.255 | 0.0586 | 0.299 | 0.750 | 0.696 |
| 1 | 59.6 | 0.454 | 0.145 | 0.401 | 0.0411 | 0.358 | 1.21 | 1.16 |
| 2 | 58.4 | 0.585 | 0.160 | 0.255 | 0.0495 | 0.445 | 1.75 | 1.47 |
| 3 | 56.1 | 0.515 | 0.121 | 0.363 | 0.0555 | 0.482 | 1.68 | 1.55 |
| 4 | 57.1 | 0.644 | 0.135 | 0.222 | 0.0535 | 0.528 | 1.83 | 1.54 |
| 5 | 73.0 | 0.708 | 0.125 | 0.168 | 0.0556 | 0.493 | 1.74 | 1.54 |
| 6 | 76.7 | 0.739 | 0.122 | 0.139 | 0.0524 | 0.535 | 1.91 | 1.61 |
| 7 | 58.6 | 0.718 | 0.123 | 0.159 | 0.0443 | 0.550 | 1.87 | 1.66 |
| 8 | 67.6 | 0.740 | 0.114 | 0.147 | 0.0392 | 0.555 | 1.96 | 1.69 |
| 9 | 64.5 | 0.696 | 0.0995 | 0.204 | 0.0394 | 0.453 | 1.86 | 1.73 |
| 10 | 69.0 | 0.598 | 0.0786 | 0.323 | 0.0380 | 0.394 | 1.92 | 1.78 |
| 11 | 59.1 | 0.706 | 0.0923 | 0.202 | 0.0360 | 0.384 | 1.87 | 1.79 |
| 12 | 55.1 | 0.724 | 0.0979 | 0.178 | 0.0320 | 0.397 | 1.90 | 1.84 |
| 13 | 56.6 | 0.727 | 0.0947 | 0.178 | 0.0268 | 0.443 | 1.94 | 1.86 |
| 14 | 64.9 | 0.757 | 0.0852 | 0.158 | 0.0240 | 0.436 | 1.88 | 1.89 |
| 15 | 67.0 | 0.713 | 0.0801 | 0.207 | 0.0252 | 0.405 | 1.95 | 1.98 |
| 16 | 105 | 0.804 | 0.0442 | 0.152 | 0.0438 | 0.254 | 2.14 | 2.05 |
| 17 | 88.1 | 0.742 | 0.0331 | 0.225 | 0.0207 | 0.385 | 2.19 | 2.03 |
| 18 | 95.1 | 0.753 | 0.0281 | 0.219 | 0.0194 | 0.365 | 2.16 | 2.07 |
| 19 | 102 | 0.763 | 0.0189 | 0.218 | 0.0208 | 0.278 | 2.16 | 2.09 |
| 20 | 104 | 0.704 | 0.0143 | 0.282 | 0.0151 | 0.386 | 2.24 | 2.22 |
| 21 | 113 | 0.708 | 0.0109 | 0.281 | 0.0113 | 0.470 | 2.27 | 2.24 |
| 22 | 126 | 0.671 | 0.00884 | 0.320 | 0.00701 | 0.697 | 2.29 | 2.28 |
| 23 | 138 | 0.678 | 0.00807 | 0.314 | 0.00490 | 0.860 | 2.34 | 2.26 |
| 24 | 144 | 0.599 | 0.00574 | 0.396 | 0.00653 | 0.844 | 2.27 | 2.26 |
| 25 | 157 | 0.604 | 0.00473 | 0.391 | 0.00759 | 0.799 | 2.28 | 2.27 |
| 26 | 161 | 0.484 | 0.00345 | 0.513 | 0.0121 | 0.632 | 2.14 | 2.27 |
| 27 | 135 | 0.386 | 0.00115 | 0.613 | 0.0152 | 0.362 | 1.53 | 2.19 |

## h. Anomalies

- the mask needs a scale of 76.7 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.500
- validation_kl ends +9.8% above its best (step 650)
