# Digest: il06-joint-fresh-b4-lr0.0003-K1792-s42

## a. Header

- run: il06-joint-fresh-b4-lr0.0003-K1792-s42
- parent: il06-joint-fresh-b2-lr0.0003-K1792-s42
- git commit: b12478d89a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 4 times 40,000 contexts, each read once; the correction at 0.0003
- config diff from the parent:
  - optim.train_contexts: 80000 -> 160000
  - trainable.mask.average_from_step: 9500 -> 19000

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b4-lr0.0003-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: yes (active_count 1789 against K 1792, -0.2%)
- NaN or spike: yes (0 non-finite values, 8 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.35% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.382 against train_kl_window_mean 0.390 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.387 | 0.414 [-6.6%] | 0.989 [-60.9%] | 0.379 [+2.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.369 | 0.402 [-8.2%] | 0.961 [-61.6%] | 0.363 [+1.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.369 | 0.402 [-8.2%] | 0.957 [-61.5%] | 0.362 [+1.9%] |
| active_count, final step (neurons per token; nearer K is better) | 1789 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 20000 | 20000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 900: spike: one training batch at 1.84 nats against a mean of 0.789 before it
- step 5400: spike: one training batch at 1.65 nats against a mean of 0.637 before it
- step 5500: selection numbers at 90% of their final movement
- step 7150: output_share_from_bypass at 90% of its final value
- step 8200: bypass matrix at 90% of its final norm
- step 8400: re-mixing matrix at 90% of its final change
- step 11150: spike: one training batch at 1.13 nats against a mean of 0.513 before it
- step 20000: best validation_kl on the probe batch: 0.369 nats
- step 20000: active_count within 1% of K from here on
- step 20000: multiplier within 1% of its final value (0.0852) from here on
- step 20000: kept set never stops changing (final rate 0.190 per 100 steps)
- step 20000: correction never stops changing (final ratio 0.000232)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 2.72 | 3.34 | 4520 | 2.22 | 0.00543 | 0.191 | 0.385 | 0.00850 |
| 20 | 1.38 | 1.76 | 4490 | 4.04 | 0.0232 | 0.200 | 0.924 | 0.0173 |
| 50 | 0.893 | 0.920 | 2600 | 6.08 | 0.191 | 0.281 | 2.25 | 0.0262 |
| 100 | 1.27 | 1.08 | 1710 | 5.95 | 0.468 | 0.338 | 5.14 | 0.0391 |
| 210 | 0.840 | 0.813 | 1580 | 5.45 | 0.615 | 0.349 | 10.5 | 0.0517 |
| 450 | 0.837 | 0.821 | 1660 | 4.39 | 0.848 | 0.384 | 17.5 | 0.0702 |
| 950 | 0.731 | 0.747 | 1730 | 1.98 | 1.02 | 0.400 | 26.5 | 0.0830 |
| 2050 | 0.653 | 0.653 | 1770 | 0.224 | 1.23 | 0.412 | 40.0 | 0.104 |
| 4350 | 0.650 | 0.664 | 1800 | 0.170 | 1.59 | 0.408 | 63.3 | 0.137 |
| 9350 | 0.556 | 0.546 | 1790 | 0.0679 | 1.94 | 0.383 | 93.0 | 0.166 |
| 20000 | 0.369 | 0.391 | 1790 | 0.0852 | 1.91 | 0.367 | 101 | 0.176 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 55.9 | 0.230 | 0.653 | 0.117 | 0.542 | 0.631 | 21.1 | 12.6 |
| 1 | 23.5 | 0.300 | 0.573 | 0.127 | 0.437 | 1.85 | 19.5 | 12.1 |
| 2 | 24.8 | 0.307 | 0.585 | 0.108 | 0.471 | 1.82 | 21.2 | 12.4 |
| 3 | 24.0 | 0.378 | 0.505 | 0.117 | 0.353 | 1.88 | 20.7 | 13.1 |
| 4 | 27.3 | 0.468 | 0.443 | 0.0892 | 0.338 | 1.93 | 20.1 | 13.5 |
| 5 | 34.2 | 0.431 | 0.455 | 0.114 | 0.274 | 1.73 | 20.9 | 13.4 |
| 6 | 36.4 | 0.462 | 0.464 | 0.0733 | 0.402 | 1.68 | 21.2 | 13.7 |
| 7 | 32.0 | 0.480 | 0.426 | 0.0947 | 0.201 | 1.73 | 21.2 | 13.7 |
| 8 | 34.1 | 0.460 | 0.439 | 0.101 | 0.200 | 1.59 | 21.0 | 13.7 |
| 9 | 34.9 | 0.451 | 0.416 | 0.133 | 0.189 | 1.49 | 20.2 | 14.1 |
| 10 | 36.5 | 0.418 | 0.394 | 0.188 | 0.172 | 1.55 | 19.6 | 14.6 |
| 11 | 36.4 | 0.430 | 0.430 | 0.140 | 0.189 | 1.59 | 20.0 | 15.1 |
| 12 | 34.9 | 0.428 | 0.427 | 0.145 | 0.105 | 1.58 | 19.9 | 15.3 |
| 13 | 35.2 | 0.425 | 0.438 | 0.137 | 0.0998 | 1.60 | 19.8 | 15.8 |
| 14 | 41.5 | 0.439 | 0.421 | 0.140 | 0.107 | 1.64 | 19.5 | 16.2 |
| 15 | 44.8 | 0.408 | 0.394 | 0.198 | 0.176 | 1.60 | 19.3 | 16.9 |
| 16 | 60.6 | 0.477 | 0.336 | 0.187 | 0.140 | 1.55 | 18.3 | 18.1 |
| 17 | 66.9 | 0.584 | 0.262 | 0.154 | 0.102 | 1.69 | 18.2 | 18.4 |
| 18 | 85.0 | 0.581 | 0.255 | 0.164 | 0.0952 | 1.89 | 18.1 | 19.3 |
| 19 | 116 | 0.609 | 0.208 | 0.183 | 0.0925 | 1.84 | 17.4 | 20.0 |
| 20 | 112 | 0.608 | 0.183 | 0.210 | 0.0772 | 2.14 | 17.2 | 19.9 |
| 21 | 118 | 0.614 | 0.139 | 0.247 | 0.0756 | 2.70 | 16.9 | 19.8 |
| 22 | 97.9 | 0.591 | 0.134 | 0.276 | 0.0627 | 3.27 | 17.1 | 19.1 |
| 23 | 83.3 | 0.581 | 0.135 | 0.284 | 0.0559 | 3.96 | 17.4 | 18.8 |
| 24 | 89.4 | 0.523 | 0.114 | 0.362 | 0.0594 | 4.06 | 17.1 | 19.2 |
| 25 | 113 | 0.558 | 0.130 | 0.312 | 0.0548 | 3.72 | 16.9 | 20.4 |
| 26 | 166 | 0.536 | 0.116 | 0.348 | 0.102 | 3.28 | 15.8 | 22.0 |
| 27 | 124 | 0.328 | 0.0524 | 0.620 | 0.921 | 4.34 | 14.3 | 22.6 |

## h. Anomalies

- layer 27 alone costs 0.921 nats, 5.37 times the median layer
- selection gradient is near noise at the end: half-batch sign agreement 0.498
- layers whose output is more than half bypass: [0, 1, 2, 3]
