# Digest: il06-mask-thr0.01-K1792-s42

## a. Header

- run: il06-mask-thr0.01-K1792-s42
- parent: il06-mask-K4312-s42
- git commit: a34aae40f6
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: 64 neurons a layer on average (K = 1,792) in place of 154; thresholds at 0.01, no correction
- config diff from the parent:
  - eval.matched.target_l0: 4312.0 -> 1792.0
  - objective.terms: [{'count': 'active', 'target': 4312.0, 'sense': 'upper', ... -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...
  - optim.lr: 0.1 -> 0.01
  - trainable.mask.initial_active: 4312.0 -> 1792.0
  - trainable.mask.units: (absent) -> neuron

## b. Hypothesis and predictions

**Hypothesis**

For B4: the thresholds keep the rate chosen for the mask alone, and no mask-alone run exists at this count. The two-rate procedure of 21 Nov: the lower validation KL at exactly K is kept.

**Predictions**

- at 1% and at 5% the rate 0.1 was chosen; expected here too
- compare with il06-mask-thr0.1-K1792-s42

## c. Health flags

- reached the count: no (active_count 1896 against K 1792, +5.8%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.63% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.68 against train_kl_window_mean 1.22 over the last 10% of steps (+38.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.22 | 0.435 [+179.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.72 | 0.429 [+301.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 1.68 | 0.429 [+291.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1896 | 1792 | - | - |
| trained numbers (count) | 86016 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2400: selection numbers at 90% of their final movement
- step 4950: best validation_kl on the probe batch: 1.66 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (1.38) from here on
- step 5000: kept set never stops changing (final rate 0.355 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 5.52 | - | 2060 | - | 0 | 0.207 | 0 |
| 10 | 5.54 | 4.78 | 2090 | 0 | 0.000561 | 0.206 | 0 |
| 20 | 5.53 | 4.83 | 2100 | 0.0416 | 0.00177 | 0.206 | 0 |
| 40 | 5.39 | 4.47 | 2190 | 0.0298 | 0.00605 | 0.204 | 0 |
| 60 | 5.15 | 4.59 | 2320 | 0.435 | 0.0127 | 0.203 | 0 |
| 120 | 4.09 | 3.32 | 2590 | 1.81 | 0.0471 | 0.218 | 0 |
| 220 | 3.17 | 2.43 | 2390 | 4.45 | 0.136 | 0.268 | 0 |
| 420 | 2.62 | 2.10 | 1950 | 5.88 | 0.276 | 0.312 | 0 |
| 800 | 2.13 | 1.65 | 1890 | 5.28 | 0.364 | 0.330 | 0 |
| 1450 | 1.93 | 1.43 | 1890 | 3.58 | 0.438 | 0.342 | 0 |
| 2700 | 1.76 | 1.26 | 1900 | 1.73 | 0.512 | 0.355 | 0 |
| 5000 | 1.68 | 1.26 | 1900 | 1.38 | 0.554 | 0.361 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 64.5 | 0.691 | 0 | 0.309 | 0.714 | 0.0984 |
| 1 | 57.2 | 0.533 | 0 | 0.467 | 0.0735 | 0.188 |
| 2 | 46.3 | 0.605 | 0 | 0.395 | 0.0712 | 0.236 |
| 3 | 44.9 | 0.621 | 0 | 0.379 | 0.0709 | 0.285 |
| 4 | 50.8 | 0.719 | 0 | 0.281 | 0.0656 | 0.291 |
| 5 | 53.7 | 0.746 | 0 | 0.254 | 0.0637 | 0.274 |
| 6 | 52.8 | 0.807 | 0 | 0.193 | 0.0568 | 0.286 |
| 7 | 46.8 | 0.771 | 0 | 0.229 | 0.0468 | 0.312 |
| 8 | 47.5 | 0.786 | 0 | 0.214 | 0.0368 | 0.301 |
| 9 | 50.3 | 0.742 | 0 | 0.258 | 0.0356 | 0.304 |
| 10 | 65.2 | 0.671 | 0 | 0.329 | 0.0347 | 0.336 |
| 11 | 60.9 | 0.763 | 0 | 0.237 | 0.0323 | 0.337 |
| 12 | 61.7 | 0.757 | 0 | 0.243 | 0.0305 | 0.345 |
| 13 | 59.9 | 0.765 | 0 | 0.235 | 0.0254 | 0.368 |
| 14 | 75.2 | 0.784 | 0 | 0.216 | 0.0253 | 0.415 |
| 15 | 84.3 | 0.739 | 0 | 0.261 | 0.0288 | 0.469 |
| 16 | 141 | 0.808 | 0 | 0.192 | 0.0365 | 0.507 |
| 17 | 86.6 | 0.740 | 0 | 0.260 | 0.0277 | 0.569 |
| 18 | 95.9 | 0.750 | 0 | 0.250 | 0.0296 | 0.685 |
| 19 | 119 | 0.721 | 0 | 0.279 | 0.0340 | 0.754 |
| 20 | 99.6 | 0.648 | 0 | 0.352 | 0.0299 | 0.900 |
| 21 | 79.0 | 0.590 | 0 | 0.410 | 0.0270 | 1.17 |
| 22 | 60.2 | 0.524 | 0 | 0.476 | 0.0182 | 1.47 |
| 23 | 52.1 | 0.528 | 0 | 0.472 | 0.0140 | 1.79 |
| 24 | 53.6 | 0.443 | 0 | 0.557 | 0.0126 | 1.84 |
| 25 | 56.5 | 0.461 | 0 | 0.539 | 0.0150 | 1.68 |
| 26 | 68.4 | 0.481 | 0 | 0.519 | 0.0242 | 1.48 |
| 27 | 62.2 | 0.293 | 0 | 0.707 | 0.0282 | 1.78 |

## h. Anomalies

- layer 0 alone costs 0.714 nats, 22.1 times the median layer
- selection gradient is near noise at the end: half-batch sign agreement 0.502
