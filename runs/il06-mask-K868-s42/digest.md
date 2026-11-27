# Digest: il06-mask-K868-s42

## a. Header

- run: il06-mask-K868-s42
- parent: nq06-M-dual-K868-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 868 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: the mask alone of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

Reference run at 1%: the learned thresholds with no correction. It shows what the mask's gain over top-k is made of: its split of K across layers, or which neurons it keeps inside a layer (explanation C).

**Predictions**

- validation KL at exactly K within 2% of the run of 26 Nov
- kept_share_inside_own_count_topk: above 0.9 means the mask ranks like top-k inside a token and layer and its gain is the split across layers (C); under 0.7 means the gain is neuron choice
- kept_overlap_with_topk well under 1 and per-layer active_count far from uniform (the run of 26 Nov kept 92 to 277 a layer at 5%)
- selection_movement_from_start keeps growing past step 1000

## c. Health flags

- reached the count: no (active_count 856.5 against K 868.0, -1.3%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.52% of itself over the last 10% of steps)
- train-validation gap: validation_kl 1.40 against train_kl_window_mean 1.44 over the last 10% of steps (-3.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 1.44 | 0.557 [+158.6%] | 1.44 [+0.0%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 1.41 | 0.547 [+158.1%] | 1.41 [+0.0%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 1.41 | 0.547 [+157.4%] | 1.41 [+0.0%] | - |
| active_count, final step (neurons per token; nearer K is better) | 856.5 | 868.0 | 856.5 | - |
| trained numbers (count) | 86016 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2300: selection numbers at 90% of their final movement
- step 4800: best validation_kl on the probe batch: 1.38 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (1.06) from here on
- step 5000: kept set never stops changing (final rate 0.348 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 6.65 | - | 1360 | - | 0 | 0.146 | 0 |
| 10 | 6.55 | 5.66 | 1400 | 0 | 0.00423 | 0.145 | 0 |
| 20 | 6.43 | 5.69 | 1480 | 0.677 | 0.0128 | 0.141 | 0 |
| 40 | 5.63 | 4.97 | 1600 | 0.665 | 0.0416 | 0.140 | 0 |
| 60 | 5.01 | 4.52 | 1510 | 2.17 | 0.0907 | 0.171 | 0 |
| 120 | 3.36 | 2.80 | 1030 | 3.76 | 0.340 | 0.263 | 0 |
| 220 | 2.79 | 2.21 | 915 | 3.76 | 0.532 | 0.288 | 0 |
| 420 | 2.41 | 1.93 | 869 | 3.59 | 0.704 | 0.300 | 0 |
| 800 | 1.77 | 1.69 | 867 | 2.79 | 0.878 | 0.298 | 0 |
| 1450 | 1.64 | 1.56 | 837 | 1.80 | 1.06 | 0.297 | 0 |
| 2700 | 1.47 | 1.48 | 872 | 1.22 | 1.24 | 0.295 | 0 |
| 5000 | 1.41 | 1.47 | 857 | 1.06 | 1.33 | 0.299 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 38.9 | 0.672 | 0 | 0.328 | 0.171 | 0.377 |
| 1 | 22.2 | 0.493 | 0 | 0.507 | 0.0918 | 0.647 |
| 2 | 15.9 | 0.561 | 0 | 0.439 | 0.0898 | 0.728 |
| 3 | 15.8 | 0.588 | 0 | 0.412 | 0.0909 | 0.825 |
| 4 | 17.2 | 0.690 | 0 | 0.310 | 0.0779 | 0.820 |
| 5 | 21.1 | 0.710 | 0 | 0.290 | 0.0770 | 0.819 |
| 6 | 19.3 | 0.775 | 0 | 0.225 | 0.0722 | 0.872 |
| 7 | 16.0 | 0.729 | 0 | 0.271 | 0.0580 | 0.949 |
| 8 | 17.7 | 0.751 | 0 | 0.249 | 0.0459 | 0.924 |
| 9 | 18.6 | 0.703 | 0 | 0.297 | 0.0459 | 0.873 |
| 10 | 26.7 | 0.618 | 0 | 0.382 | 0.0468 | 0.938 |
| 11 | 18.4 | 0.695 | 0 | 0.305 | 0.0403 | 0.974 |
| 12 | 20.8 | 0.698 | 0 | 0.302 | 0.0379 | 0.997 |
| 13 | 18.3 | 0.700 | 0 | 0.300 | 0.0321 | 1.07 |
| 14 | 29.6 | 0.736 | 0 | 0.264 | 0.0333 | 1.16 |
| 15 | 34.0 | 0.682 | 0 | 0.318 | 0.0378 | 1.24 |
| 16 | 73.2 | 0.791 | 0 | 0.209 | 0.0495 | 1.24 |
| 17 | 40.6 | 0.727 | 0 | 0.273 | 0.0387 | 1.47 |
| 18 | 48.4 | 0.733 | 0 | 0.267 | 0.0418 | 1.69 |
| 19 | 64.9 | 0.705 | 0 | 0.295 | 0.0506 | 1.75 |
| 20 | 57.7 | 0.639 | 0 | 0.361 | 0.0438 | 2.05 |
| 21 | 44.9 | 0.578 | 0 | 0.422 | 0.0396 | 2.57 |
| 22 | 31.3 | 0.506 | 0 | 0.494 | 0.0277 | 3.20 |
| 23 | 25.4 | 0.497 | 0 | 0.503 | 0.0215 | 3.79 |
| 24 | 23.8 | 0.409 | 0 | 0.591 | 0.0205 | 3.77 |
| 25 | 23.9 | 0.401 | 0 | 0.599 | 0.0247 | 3.19 |
| 26 | 33.4 | 0.429 | 0 | 0.571 | 0.0355 | 2.82 |
| 27 | 38.4 | 0.260 | 0 | 0.740 | 0.0366 | 3.06 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.508
