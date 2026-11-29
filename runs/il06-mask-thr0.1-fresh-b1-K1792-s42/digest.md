# Digest: il06-mask-thr0.1-fresh-b1-K1792-s42

## a. Header

- run: il06-mask-thr0.1-fresh-b1-K1792-s42
- parent: il06-mask-thr0.1-K1792-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: the earlier mask alone (thresholds in each neuron's own scale, rate 0.1) on the fresh contexts, 64 a layer
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, E: the earlier mask alone, as the reference for the frozen form without the correction.

**Predictions**

- at 64 a layer within 5% of the same arm on the old text (0.989)
- the count ends within 1% of K

## c. Health flags

- reached the count: yes (active_count 1796 against K 1792, +0.2%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.10% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.961 against train_kl_window_mean 0.989 over the last 10% of steps (-2.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.992 | 0.430 [+130.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.957 | 0.422 [+126.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.956 | 0.422 [+126.4%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1796 | 1792 | - | - |
| trained numbers (count) | 86016 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2200: selection numbers at 90% of their final movement
- step 4550: best validation_kl on the probe batch: 0.954 nats
- step 4750: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.663) from here on
- step 5000: kept set never stops changing (final rate 0.344 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 |
| 10 | 5.29 | 4.52 | 2320 | 0.290 | 0.00573 | 0.198 | 0 |
| 20 | 4.93 | 4.55 | 2470 | 0.479 | 0.0180 | 0.200 | 0 |
| 40 | 3.89 | 3.73 | 3010 | 1.41 | 0.0619 | 0.210 | 0 |
| 60 | 2.89 | 2.46 | 2920 | 2.48 | 0.140 | 0.253 | 0 |
| 120 | 2.12 | 1.64 | 1940 | 3.28 | 0.396 | 0.325 | 0 |
| 220 | 1.88 | 1.38 | 1870 | 3.04 | 0.535 | 0.338 | 0 |
| 420 | 1.61 | 1.21 | 1770 | 2.68 | 0.674 | 0.347 | 0 |
| 800 | 1.11 | 1.13 | 1790 | 1.89 | 0.834 | 0.347 | 0 |
| 1450 | 1.05 | 1.07 | 1770 | 1.13 | 1.01 | 0.346 | 0 |
| 2700 | 0.995 | 1.04 | 1780 | 0.790 | 1.18 | 0.347 | 0 |
| 5000 | 0.956 | 1.01 | 1800 | 0.663 | 1.25 | 0.357 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 77.8 | 0.690 | 0 | 0.310 | 0.0961 | 0.419 |
| 1 | 49.6 | 0.532 | 0 | 0.468 | 0.0742 | 0.673 |
| 2 | 38.9 | 0.561 | 0 | 0.439 | 0.0780 | 0.732 |
| 3 | 36.2 | 0.614 | 0 | 0.386 | 0.0792 | 0.826 |
| 4 | 38.1 | 0.711 | 0 | 0.289 | 0.0702 | 0.795 |
| 5 | 40.8 | 0.732 | 0 | 0.268 | 0.0688 | 0.785 |
| 6 | 41.2 | 0.799 | 0 | 0.201 | 0.0635 | 0.802 |
| 7 | 33.4 | 0.757 | 0 | 0.243 | 0.0501 | 0.899 |
| 8 | 32.2 | 0.769 | 0 | 0.231 | 0.0407 | 0.882 |
| 9 | 37.4 | 0.729 | 0 | 0.271 | 0.0398 | 0.877 |
| 10 | 55.7 | 0.654 | 0 | 0.346 | 0.0386 | 0.923 |
| 11 | 45.4 | 0.737 | 0 | 0.263 | 0.0343 | 0.906 |
| 12 | 44.2 | 0.721 | 0 | 0.279 | 0.0331 | 0.952 |
| 13 | 41.7 | 0.734 | 0 | 0.266 | 0.0277 | 1.03 |
| 14 | 58.1 | 0.763 | 0 | 0.237 | 0.0280 | 1.09 |
| 15 | 69.8 | 0.705 | 0 | 0.295 | 0.0307 | 1.16 |
| 16 | 135 | 0.804 | 0 | 0.196 | 0.0370 | 1.13 |
| 17 | 88.2 | 0.749 | 0 | 0.251 | 0.0293 | 1.25 |
| 18 | 99.3 | 0.759 | 0 | 0.241 | 0.0302 | 1.43 |
| 19 | 131 | 0.736 | 0 | 0.264 | 0.0337 | 1.43 |
| 20 | 116 | 0.667 | 0 | 0.333 | 0.0295 | 1.63 |
| 21 | 93.4 | 0.613 | 0 | 0.387 | 0.0255 | 2.13 |
| 22 | 64.4 | 0.548 | 0 | 0.452 | 0.0186 | 2.71 |
| 23 | 57.6 | 0.557 | 0 | 0.443 | 0.0143 | 3.30 |
| 24 | 58.3 | 0.472 | 0 | 0.528 | 0.0131 | 3.45 |
| 25 | 61.0 | 0.483 | 0 | 0.517 | 0.0150 | 3.25 |
| 26 | 82.1 | 0.513 | 0 | 0.487 | 0.0203 | 2.97 |
| 27 | 69.4 | 0.298 | 0 | 0.702 | 0.0179 | 3.76 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
