# Digest: il06-mask-K25816-s42

## a. Header

- run: il06-mask-K25816-s42
- parent: nq06-M-dual-lr0.01-K25816-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 25816 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: the mask alone of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

Reference run at 30%: the learned thresholds with no correction. It shows what the mask's gain over top-k is made of: its split of K across layers, or which neurons it keeps inside a layer (explanation C).

**Predictions**

- validation KL at exactly K within 2% of the run of 26 Nov
- kept_share_inside_own_count_topk: above 0.9 means the mask ranks like top-k inside a token and layer and its gain is the split across layers (C); under 0.7 means the gain is neuron choice
- kept_overlap_with_topk well under 1 and per-layer active_count far from uniform (the run of 26 Nov kept 92 to 277 a layer at 5%)
- selection_movement_from_start keeps growing past step 1000

## c. Health flags

- reached the count: yes (active_count 25674 against K 25816, -0.6%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.84% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.0757 against train_kl_window_mean 0.0794 over the last 10% of steps (-4.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.0793 | 0.0875 [-9.5%] | 0.0793 [+0.0%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.0749 | 0.0924 [-18.9%] | 0.0749 [+0.0%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.0756 | 0.0924 [-18.2%] | 0.0756 [+0.0%] | - |
| active_count, final step (neurons per token; nearer K is better) | 25674 | 25816 | 25674 | - |
| trained numbers (count) | 86016 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 130: active_count within 1% of K from here on
- step 1950: selection numbers at 90% of their final movement
- step 4800: best validation_kl on the probe batch: 0.0748 nats
- step 4850: spike: one training batch at 0.179 nats against a mean of 0.0801 before it
- step 5000: multiplier within 1% of its final value (0.261) from here on
- step 5000: kept set never stops changing (final rate 0.125 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 0.254 | - | 25600 | - | 0 | 0.647 | 0 |
| 10 | 0.255 | 0.254 | 25700 | 0.00193 | 0.00179 | 0.647 | 0 |
| 20 | 0.238 | 0.249 | 25700 | 0 | 0.00539 | 0.648 | 0 |
| 40 | 0.216 | 0.226 | 26100 | 0.0289 | 0.0169 | 0.650 | 0 |
| 60 | 0.187 | 0.194 | 26400 | 0.105 | 0.0313 | 0.654 | 0 |
| 120 | 0.151 | 0.146 | 26100 | 0.255 | 0.0857 | 0.673 | 0 |
| 220 | 0.127 | 0.123 | 25700 | 0.255 | 0.154 | 0.687 | 0 |
| 420 | 0.112 | 0.106 | 25600 | 0.259 | 0.232 | 0.695 | 0 |
| 800 | 0.0968 | 0.0941 | 25700 | 0.249 | 0.323 | 0.698 | 0 |
| 1450 | 0.0902 | 0.0846 | 25800 | 0.261 | 0.409 | 0.692 | 0 |
| 2700 | 0.0800 | 0.0833 | 25700 | 0.258 | 0.474 | 0.687 | 0 |
| 5000 | 0.0756 | 0.0803 | 25700 | 0.261 | 0.494 | 0.689 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 1270 | 0.744 | 0 | 0.256 | 0.00621 | 0.288 |
| 1 | 1200 | 0.639 | 0 | 0.361 | 0.00523 | 0.316 |
| 2 | 1300 | 0.715 | 0 | 0.285 | 0.00578 | 0.278 |
| 3 | 1330 | 0.721 | 0 | 0.279 | 0.00432 | 0.282 |
| 4 | 1350 | 0.781 | 0 | 0.219 | 0.00503 | 0.295 |
| 5 | 1310 | 0.808 | 0 | 0.192 | 0.00418 | 0.292 |
| 6 | 1240 | 0.856 | 0 | 0.144 | 0.00434 | 0.263 |
| 7 | 1140 | 0.831 | 0 | 0.169 | 0.00388 | 0.235 |
| 8 | 1040 | 0.828 | 0 | 0.172 | 0.00373 | 0.217 |
| 9 | 998 | 0.782 | 0 | 0.218 | 0.00371 | 0.238 |
| 10 | 965 | 0.711 | 0 | 0.289 | 0.00317 | 0.280 |
| 11 | 933 | 0.804 | 0 | 0.196 | 0.00304 | 0.290 |
| 12 | 895 | 0.792 | 0 | 0.208 | 0.00280 | 0.329 |
| 13 | 806 | 0.799 | 0 | 0.201 | 0.00288 | 0.375 |
| 14 | 789 | 0.803 | 0 | 0.197 | 0.00279 | 0.406 |
| 15 | 837 | 0.756 | 0 | 0.244 | 0.00266 | 0.419 |
| 16 | 961 | 0.818 | 0 | 0.182 | 0.00246 | 0.466 |
| 17 | 822 | 0.764 | 0 | 0.236 | 0.00239 | 0.466 |
| 18 | 850 | 0.772 | 0 | 0.228 | 0.00240 | 0.493 |
| 19 | 901 | 0.753 | 0 | 0.247 | 0.00227 | 0.511 |
| 20 | 820 | 0.694 | 0 | 0.306 | 0.00223 | 0.584 |
| 21 | 753 | 0.644 | 0 | 0.356 | 0.00201 | 0.716 |
| 22 | 620 | 0.595 | 0 | 0.405 | 0.00188 | 0.871 |
| 23 | 533 | 0.621 | 0 | 0.379 | 0.00168 | 1.06 |
| 24 | 498 | 0.563 | 0 | 0.437 | 0.00172 | 1.14 |
| 25 | 505 | 0.607 | 0 | 0.393 | 0.00169 | 1.16 |
| 26 | 597 | 0.616 | 0 | 0.384 | 0.00192 | 1.12 |
| 27 | 399 | 0.354 | 0 | 0.646 | 0.00164 | 1.97 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
