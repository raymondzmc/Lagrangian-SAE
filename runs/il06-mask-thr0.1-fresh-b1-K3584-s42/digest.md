# Digest: il06-mask-thr0.1-fresh-b1-K3584-s42

## a. Header

- run: il06-mask-thr0.1-fresh-b1-K3584-s42
- parent: il06-mask-thr0.1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: the earlier mask alone (thresholds in each neuron's own scale, rate 0.1) on the fresh contexts, 128 a layer
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]
  - eval.matched.target_l0: 1792.0 -> 3584.0
  - objective.terms: [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 3584.0, 'sense': 'upper', ...
  - trainable.mask.initial_active: 1792.0 -> 3584.0

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, E: the earlier mask alone, as the reference for the frozen form without the correction.

**Predictions**

- at 64 a layer within 5% of the same arm on the old text (0.989)
- the count ends within 1% of K

## c. Health flags

- reached the count: yes (active_count 3559 against K 3584, -0.7%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.36% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.663 against train_kl_window_mean 0.677 over the last 10% of steps (-2.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.681 | 0.334 [+103.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.666 | 0.318 [+109.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.651 | 0.318 [+104.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3559 | 3584 | - | - |
| trained numbers (count) | 86016 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1950: selection numbers at 90% of their final movement
- step 4950: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.651 nats
- step 5000: multiplier within 1% of its final value (0.426) from here on
- step 5000: kept set never stops changing (final rate 0.311 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 3.96 | - | 4100 | - | 0 | 0.269 | 0 |
| 10 | 3.71 | 3.16 | 4280 | 0.254 | 0.00766 | 0.267 | 0 |
| 20 | 3.27 | 2.99 | 4740 | 0.476 | 0.0240 | 0.268 | 0 |
| 40 | 2.33 | 2.08 | 5530 | 1.34 | 0.0762 | 0.284 | 0 |
| 60 | 1.71 | 1.30 | 4670 | 1.93 | 0.160 | 0.334 | 0 |
| 120 | 1.31 | 0.967 | 3700 | 2.10 | 0.372 | 0.392 | 0 |
| 220 | 0.911 | 0.840 | 3530 | 1.95 | 0.503 | 0.400 | 0 |
| 420 | 0.788 | 0.772 | 3510 | 1.64 | 0.643 | 0.406 | 0 |
| 800 | 0.751 | 0.758 | 3550 | 1.08 | 0.810 | 0.400 | 0 |
| 1450 | 0.735 | 0.733 | 3550 | 0.686 | 0.982 | 0.393 | 0 |
| 2700 | 0.693 | 0.718 | 3520 | 0.528 | 1.14 | 0.397 | 0 |
| 5000 | 0.651 | 0.692 | 3560 | 0.426 | 1.18 | 0.413 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 157 | 0.705 | 0 | 0.295 | 0.0795 | 0.452 |
| 1 | 116 | 0.569 | 0 | 0.431 | 0.0589 | 0.730 |
| 2 | 98.9 | 0.599 | 0 | 0.401 | 0.0673 | 0.723 |
| 3 | 95.2 | 0.644 | 0 | 0.356 | 0.0641 | 0.789 |
| 4 | 96.9 | 0.729 | 0 | 0.271 | 0.0623 | 0.740 |
| 5 | 97.9 | 0.752 | 0 | 0.248 | 0.0589 | 0.717 |
| 6 | 96.7 | 0.814 | 0 | 0.186 | 0.0532 | 0.749 |
| 7 | 77.3 | 0.785 | 0 | 0.215 | 0.0416 | 0.819 |
| 8 | 69.6 | 0.784 | 0 | 0.216 | 0.0345 | 0.857 |
| 9 | 81.0 | 0.746 | 0 | 0.254 | 0.0331 | 0.885 |
| 10 | 109 | 0.674 | 0 | 0.326 | 0.0300 | 0.915 |
| 11 | 105 | 0.767 | 0 | 0.233 | 0.0274 | 0.896 |
| 12 | 97.0 | 0.750 | 0 | 0.250 | 0.0263 | 0.921 |
| 13 | 91.7 | 0.756 | 0 | 0.244 | 0.0228 | 1.03 |
| 14 | 114 | 0.776 | 0 | 0.224 | 0.0222 | 1.07 |
| 15 | 133 | 0.722 | 0 | 0.278 | 0.0247 | 1.10 |
| 16 | 236 | 0.811 | 0 | 0.189 | 0.0251 | 1.08 |
| 17 | 175 | 0.757 | 0 | 0.243 | 0.0197 | 1.12 |
| 18 | 186 | 0.769 | 0 | 0.231 | 0.0201 | 1.25 |
| 19 | 234 | 0.746 | 0 | 0.254 | 0.0206 | 1.20 |
| 20 | 210 | 0.680 | 0 | 0.320 | 0.0177 | 1.37 |
| 21 | 175 | 0.630 | 0 | 0.370 | 0.0148 | 1.79 |
| 22 | 122 | 0.567 | 0 | 0.433 | 0.0122 | 2.21 |
| 23 | 101 | 0.583 | 0 | 0.417 | 0.00956 | 2.77 |
| 24 | 102 | 0.510 | 0 | 0.490 | 0.00845 | 2.93 |
| 25 | 118 | 0.533 | 0 | 0.467 | 0.00877 | 2.91 |
| 26 | 153 | 0.554 | 0 | 0.446 | 0.0110 | 2.79 |
| 27 | 110 | 0.306 | 0 | 0.694 | 0.0116 | 4.34 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.499
