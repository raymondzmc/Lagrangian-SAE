# Digest: il06-joint-cut-eq-thr0.002-fresh-b1-K1792-s42

## a. Header

- run: il06-joint-cut-eq-thr0.002-fresh-b1-K1792-s42
- parent: il06-joint-cut-eq-thr0.005-fresh-b1-K1792-s42
- git commit: c8a2643a14
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the thresholds' rate is 0.002 in place of 0.005, with the count held from both sides
- config diff from the parent:
  - optim.lr: 0.005 -> 0.002

## b. Hypothesis and predictions

**Hypothesis**

At 64 a layer the rate 0.002 with the old control was at 0.3755, its count 6.6% under K. With the count held, is the slower rate the better one? At 64 a layer, seed 42: baseline 0.4304, kept form 0.3581 (16.8% lower, count 0.9% under K at the end).

**Predictions**

- the count ends within 0.5% of K
- below 0.3755 by 3% or more (the count's sag was the whole problem)
- below the kept form's 0.3581 if slower thresholds select better

## c. Health flags

- reached the count: no (active_count 2051 against K 1792, +14.4%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.38% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.354 against train_kl_window_mean 0.362 over the last 10% of steps (-2.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.378 | 0.430 [-12.3%] | - | 0.358 [+5.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.363 | 0.422 [-14.1%] | - | 0.341 [+6.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.350 | 0.422 [-17.3%] | - | 0.345 [+1.3%] |
| active_count, final step (neurons per token; nearer K is better) | 2051 | 1792 | - | 1776 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 220: selection numbers at 90% of their final movement
- step 850: spike: one training batch at 1.95 nats against a mean of 0.553 before it
- step 1000: spike: one training batch at 1.27 nats against a mean of 0.522 before it
- step 1100: spike: one training batch at 1.27 nats against a mean of 0.529 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.350 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (3.54) from here on
- step 5000: kept set never stops changing (final rate 0.212 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.23 | 2.07 | 2440 | 0.358 | 0.000345 | 0.644 | 0.172 | 0.00363 |
| 20 | 1.59 | 1.40 | 2510 | 0.809 | 0.000925 | 0.639 | 0.423 | 0.00837 |
| 40 | 0.841 | 0.865 | 2580 | 1.63 | 0.00256 | 0.631 | 0.862 | 0.0142 |
| 60 | 0.691 | 0.715 | 2490 | 2.45 | 0.00697 | 0.646 | 1.23 | 0.0170 |
| 120 | 0.634 | 0.642 | 2250 | 4.36 | 0.0546 | 0.662 | 2.63 | 0.0229 |
| 220 | 0.627 | 0.632 | 1780 | 5.25 | 0.165 | 0.658 | 4.35 | 0.0303 |
| 420 | 0.685 | 0.648 | 1430 | 2.74 | 0.316 | 0.603 | 6.71 | 0.0393 |
| 800 | 0.524 | 0.553 | 1750 | -3.38 | 0.229 | 0.641 | 9.68 | 0.0466 |
| 1450 | 0.534 | 0.548 | 1410 | -0.240 | 0.423 | 0.576 | 13.5 | 0.0569 |
| 2700 | 0.476 | 0.488 | 1640 | -4.02 | 0.331 | 0.615 | 16.7 | 0.0657 |
| 5000 | 0.350 | 0.364 | 2050 | 3.54 | 0.176 | 0.603 | 17.6 | 0.0664 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 58.8 | 0.476 | 0.320 | 0.204 | 0.0853 | 0.101 | 2.34 | 1.89 |
| 1 | 66.3 | 0.430 | 0.307 | 0.263 | 0.0768 | 0.133 | 2.97 | 2.42 |
| 2 | 56.3 | 0.448 | 0.316 | 0.235 | 0.0778 | 0.179 | 3.22 | 2.65 |
| 3 | 53.0 | 0.530 | 0.262 | 0.208 | 0.0716 | 0.185 | 3.32 | 2.71 |
| 4 | 57.4 | 0.595 | 0.259 | 0.146 | 0.0672 | 0.200 | 3.28 | 2.74 |
| 5 | 60.5 | 0.593 | 0.260 | 0.147 | 0.0615 | 0.196 | 3.26 | 2.68 |
| 6 | 63.9 | 0.647 | 0.249 | 0.104 | 0.0580 | 0.197 | 3.43 | 2.75 |
| 7 | 58.1 | 0.635 | 0.236 | 0.129 | 0.0431 | 0.189 | 3.38 | 2.79 |
| 8 | 56.3 | 0.634 | 0.236 | 0.129 | 0.0380 | 0.189 | 3.43 | 2.79 |
| 9 | 50.3 | 0.613 | 0.220 | 0.167 | 0.0383 | 0.163 | 3.26 | 2.83 |
| 10 | 47.2 | 0.550 | 0.209 | 0.241 | 0.0387 | 0.148 | 3.17 | 2.94 |
| 11 | 43.9 | 0.596 | 0.226 | 0.178 | 0.0354 | 0.150 | 3.22 | 3.00 |
| 12 | 40.5 | 0.589 | 0.224 | 0.186 | 0.0310 | 0.161 | 3.24 | 3.05 |
| 13 | 41.8 | 0.601 | 0.222 | 0.177 | 0.0275 | 0.183 | 3.30 | 3.15 |
| 14 | 47.9 | 0.616 | 0.209 | 0.176 | 0.0289 | 0.175 | 3.31 | 3.22 |
| 15 | 47.6 | 0.584 | 0.190 | 0.226 | 0.0346 | 0.168 | 3.31 | 3.36 |
| 16 | 59.6 | 0.671 | 0.147 | 0.182 | 0.0445 | 0.121 | 3.34 | 3.56 |
| 17 | 61.9 | 0.686 | 0.118 | 0.196 | 0.0316 | 0.153 | 3.67 | 3.64 |
| 18 | 67.2 | 0.688 | 0.112 | 0.200 | 0.0317 | 0.135 | 3.63 | 3.80 |
| 19 | 73.4 | 0.691 | 0.0885 | 0.220 | 0.0381 | 0.126 | 3.48 | 3.95 |
| 20 | 81.7 | 0.666 | 0.0734 | 0.260 | 0.0295 | 0.124 | 3.47 | 3.99 |
| 21 | 84.9 | 0.656 | 0.0534 | 0.290 | 0.0244 | 0.121 | 3.41 | 3.99 |
| 22 | 103 | 0.627 | 0.0452 | 0.327 | 0.0156 | 0.211 | 3.47 | 3.87 |
| 23 | 116 | 0.652 | 0.0404 | 0.307 | 0.0120 | 0.272 | 3.57 | 3.79 |
| 24 | 130 | 0.600 | 0.0314 | 0.368 | 0.0110 | 0.298 | 3.56 | 3.80 |
| 25 | 149 | 0.614 | 0.0327 | 0.354 | 0.0109 | 0.294 | 3.60 | 3.89 |
| 26 | 151 | 0.622 | 0.0288 | 0.349 | 0.0183 | 0.199 | 3.43 | 3.99 |
| 27 | 123 | 0.430 | 0.0128 | 0.557 | 0.0313 | 0.149 | 2.54 | 3.90 |

## h. Anomalies

- the mask needs a scale of 1.08 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.501
