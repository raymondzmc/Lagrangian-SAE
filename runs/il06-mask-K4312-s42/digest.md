# Digest: il06-mask-K4312-s42

## a. Header

- run: il06-mask-K4312-s42
- parent: nq06-M-dual-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: the mask alone of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

Reference run at 5%: the learned thresholds with no correction. It shows what the mask's gain over top-k is made of: its split of K across layers, or which neurons it keeps inside a layer (explanation C).

**Predictions**

- validation KL at exactly K within 2% of the run of 26 Nov
- kept_share_inside_own_count_topk: above 0.9 means the mask ranks like top-k inside a token and layer and its gain is the split across layers (C); under 0.7 means the gain is neuron choice
- kept_overlap_with_topk well under 1 and per-layer active_count far from uniform (the run of 26 Nov kept 92 to 277 a layer at 5%)
- selection_movement_from_start keeps growing past step 1000

## c. Health flags

- reached the count: no (active_count 4232 against K 4312, -1.9%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.19% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.599 against train_kl_window_mean 0.611 over the last 10% of steps (-1.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.611 | 0.309 [+97.5%] | 0.611 [+0.0%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.590 | 0.294 [+100.5%] | 0.590 [+0.0%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.600 | 0.294 [+103.8%] | 0.600 [+0.0%] | - |
| active_count, final step (neurons per token; nearer K is better) | 4232 | 4312 | 4232 | - |
| trained numbers (count) | 86016 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1800: selection numbers at 90% of their final movement
- step 4050: best validation_kl on the probe batch: 0.591 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.421) from here on
- step 5000: kept set never stops changing (final rate 0.303 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 3.56 | - | 4420 | - | 0 | 0.292 | 0 |
| 10 | 3.35 | 2.75 | 4590 | 0.0608 | 0.00830 | 0.293 | 0 |
| 20 | 2.90 | 2.58 | 5190 | 0.199 | 0.0264 | 0.292 | 0 |
| 40 | 2.00 | 1.51 | 6440 | 1.10 | 0.0773 | 0.303 | 0 |
| 60 | 1.62 | 1.12 | 5670 | 1.72 | 0.156 | 0.351 | 0 |
| 120 | 0.881 | 0.828 | 4240 | 1.74 | 0.363 | 0.410 | 0 |
| 220 | 0.728 | 0.732 | 4240 | 1.59 | 0.486 | 0.421 | 0 |
| 420 | 0.684 | 0.674 | 4280 | 1.44 | 0.632 | 0.422 | 0 |
| 800 | 0.664 | 0.667 | 4170 | 0.941 | 0.806 | 0.417 | 0 |
| 1450 | 0.641 | 0.650 | 4270 | 0.619 | 0.983 | 0.402 | 0 |
| 2700 | 0.627 | 0.645 | 4280 | 0.480 | 1.13 | 0.407 | 0 |
| 5000 | 0.600 | 0.623 | 4230 | 0.421 | 1.15 | 0.430 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 190 | 0.708 | 0 | 0.292 | 0.0681 | 0.464 |
| 1 | 141 | 0.571 | 0 | 0.429 | 0.0537 | 0.747 |
| 2 | 128 | 0.635 | 0 | 0.365 | 0.0635 | 0.717 |
| 3 | 122 | 0.651 | 0 | 0.349 | 0.0605 | 0.793 |
| 4 | 120 | 0.733 | 0 | 0.267 | 0.0566 | 0.731 |
| 5 | 127 | 0.760 | 0 | 0.240 | 0.0546 | 0.717 |
| 6 | 122 | 0.818 | 0 | 0.182 | 0.0499 | 0.733 |
| 7 | 96.0 | 0.787 | 0 | 0.213 | 0.0403 | 0.818 |
| 8 | 86.4 | 0.787 | 0 | 0.213 | 0.0335 | 0.869 |
| 9 | 104 | 0.748 | 0 | 0.252 | 0.0302 | 0.883 |
| 10 | 132 | 0.678 | 0 | 0.322 | 0.0283 | 0.917 |
| 11 | 126 | 0.769 | 0 | 0.231 | 0.0258 | 0.899 |
| 12 | 120 | 0.754 | 0 | 0.246 | 0.0246 | 0.942 |
| 13 | 112 | 0.763 | 0 | 0.237 | 0.0211 | 1.03 |
| 14 | 133 | 0.781 | 0 | 0.219 | 0.0205 | 1.05 |
| 15 | 155 | 0.730 | 0 | 0.270 | 0.0223 | 1.11 |
| 16 | 275 | 0.816 | 0 | 0.184 | 0.0209 | 1.04 |
| 17 | 200 | 0.760 | 0 | 0.240 | 0.0177 | 1.10 |
| 18 | 218 | 0.770 | 0 | 0.230 | 0.0176 | 1.20 |
| 19 | 269 | 0.745 | 0 | 0.255 | 0.0175 | 1.16 |
| 20 | 237 | 0.682 | 0 | 0.318 | 0.0155 | 1.31 |
| 21 | 204 | 0.634 | 0 | 0.366 | 0.0130 | 1.65 |
| 22 | 142 | 0.572 | 0 | 0.428 | 0.0101 | 2.10 |
| 23 | 120 | 0.587 | 0 | 0.413 | 0.00807 | 2.55 |
| 24 | 118 | 0.515 | 0 | 0.485 | 0.00776 | 2.66 |
| 25 | 134 | 0.546 | 0 | 0.454 | 0.00792 | 2.67 |
| 26 | 177 | 0.563 | 0 | 0.437 | 0.00950 | 2.56 |
| 27 | 124 | 0.312 | 0 | 0.688 | 0.0107 | 4.01 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
