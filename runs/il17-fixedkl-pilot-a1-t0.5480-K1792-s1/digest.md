# Digest: il17-fixedkl-pilot-a1-t0.5480-K1792-s1

## a. Header

- run: il17-fixedkl-pilot-a1-t0.5480-K1792-s1
- parent: il17-fixedkl-pilot-a1-t0.5480-K1792-s42
- git commit: f81c4cacd1
- model: Qwen/Qwen3-1.7B; K = nan neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 (data order 1) in place of 42; attempt 1's controller at the 64-a-layer target (0.548) on Qwen3-1.7B, unchanged
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seed 42 passed at this target. On Qwen3-0.6B the 64 target passed on all three seeds and the 128 target missed narrowly
on seeds 0 and 1; Qwen3-1.7B landed nearer step 2's count than Qwen3-0.6B did.

**Predictions**

- pass: validation KL within 2% of 0.548 (0.5370 to 0.5590) and the count within 10% of step 2's 46.0 a layer
  (41.4 to 50.6)
- the count rises above its start early and comes down, as on seed 42

## c. Health flags

- reached the count: no (active_count 1245 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.502 against train_kl_window_mean 0.538 over the last 10% of steps (-6.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.535 | 0.548 [-2.4%] | - | 0.547 [-2.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.75 | 0.510 [+1223.0%] | - | 7.66 [-11.9%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.504 | 0.510 [-1.2%] | - | 0.516 [-2.4%] |
| active_count, final step (neurons per token; nearer K is better) | 1245 | 1792 | - | 1245 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: best validation_kl on the probe batch: 0.466 nats
- step 2550: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 2750: output_share_from_bypass at 90% of its final value
- step 3650: spike: one training batch at 2.26 nats against a mean of 0.527 before it
- step 3850: selection numbers at 90% of their final movement
- step 3850: spike: one training batch at 2.32 nats against a mean of 0.542 before it
- step 3900: correction_update_to_weight_ratio under 1e-4 from here on
- step 4700: spike: one training batch at 2.49 nats against a mean of 0.522 before it
- step 4950: multiplier within 1% of its final value (0.000517) from here on
- step 5000: kept set never stops changing (final rate 0.304 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1550 | - | 0 | 0.0181 | 0 | 0 |
| 10 | 3.71 | 4.29 | 1840 | 0 | 0.000776 | 0.0152 | 0.0877 | 0.000651 |
| 20 | 2.57 | 2.94 | 2540 | 0 | 0.00236 | 0.0110 | 0.256 | 0.00165 |
| 40 | 1.12 | 1.44 | 2940 | 0 | 0.00656 | 0.00953 | 0.594 | 0.00326 |
| 60 | 0.843 | 1.06 | 3310 | 0 | 0.0105 | 0.00846 | 0.841 | 0.00422 |
| 120 | 0.627 | 0.660 | 3500 | 0 | 0.0229 | 0.00799 | 1.47 | 0.00526 |
| 220 | 0.542 | 0.577 | 3760 | 0 | 0.0394 | 0.00745 | 2.35 | 0.00635 |
| 420 | 0.486 | 0.471 | 3880 | 4.36e-05 | 0.0617 | 0.00721 | 3.54 | 0.00728 |
| 800 | 0.494 | 0.494 | 2840 | 0.000287 | 0.112 | 0.00985 | 5.29 | 0.00934 |
| 1450 | 0.551 | 0.570 | 1710 | 0.000308 | 0.331 | 0.0164 | 7.52 | 0.0128 |
| 2700 | 0.509 | 0.544 | 1600 | 0.000120 | 0.419 | 0.0175 | 9.75 | 0.0152 |
| 5000 | 0.504 | 0.559 | 1240 | 0.000517 | 0.528 | 0.0225 | 10.6 | 0.0169 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 32.3 | 0.578 | 0.167 | 0.255 | 0.0805 | 0.304 | 0.777 | 0.775 |
| 1 | 27.4 | 0.435 | 0.166 | 0.399 | 0.0486 | 0.404 | 1.37 | 1.30 |
| 2 | 29.0 | 0.577 | 0.176 | 0.247 | 0.0630 | 0.537 | 1.75 | 1.50 |
| 3 | 27.2 | 0.510 | 0.136 | 0.354 | 0.0613 | 0.550 | 1.74 | 1.58 |
| 4 | 32.1 | 0.645 | 0.147 | 0.208 | 0.0657 | 0.631 | 1.89 | 1.57 |
| 5 | 41.0 | 0.700 | 0.139 | 0.161 | 0.0632 | 0.590 | 1.81 | 1.57 |
| 6 | 44.1 | 0.730 | 0.133 | 0.137 | 0.0625 | 0.649 | 1.93 | 1.61 |
| 7 | 34.5 | 0.714 | 0.131 | 0.155 | 0.0488 | 0.638 | 1.88 | 1.66 |
| 8 | 36.6 | 0.728 | 0.124 | 0.147 | 0.0479 | 0.622 | 1.93 | 1.69 |
| 9 | 31.1 | 0.680 | 0.106 | 0.213 | 0.0461 | 0.494 | 1.89 | 1.74 |
| 10 | 31.0 | 0.568 | 0.0884 | 0.343 | 0.0493 | 0.430 | 1.88 | 1.79 |
| 11 | 25.4 | 0.671 | 0.106 | 0.223 | 0.0449 | 0.438 | 1.81 | 1.81 |
| 12 | 22.6 | 0.681 | 0.118 | 0.201 | 0.0364 | 0.451 | 1.81 | 1.84 |
| 13 | 23.1 | 0.684 | 0.115 | 0.201 | 0.0341 | 0.488 | 1.85 | 1.89 |
| 14 | 27.0 | 0.714 | 0.104 | 0.181 | 0.0303 | 0.479 | 1.94 | 1.94 |
| 15 | 28.6 | 0.670 | 0.0956 | 0.235 | 0.0311 | 0.439 | 1.96 | 2.06 |
| 16 | 52.1 | 0.776 | 0.0533 | 0.171 | 0.0570 | 0.264 | 2.25 | 2.15 |
| 17 | 43.8 | 0.719 | 0.0383 | 0.243 | 0.0276 | 0.402 | 2.34 | 2.14 |
| 18 | 47.5 | 0.725 | 0.0338 | 0.242 | 0.0277 | 0.381 | 2.29 | 2.24 |
| 19 | 50.6 | 0.732 | 0.0233 | 0.245 | 0.0291 | 0.272 | 2.28 | 2.25 |
| 20 | 54.0 | 0.674 | 0.0171 | 0.309 | 0.0207 | 0.380 | 2.34 | 2.38 |
| 21 | 56.5 | 0.676 | 0.0131 | 0.311 | 0.0178 | 0.454 | 2.37 | 2.40 |
| 22 | 63.0 | 0.635 | 0.0108 | 0.354 | 0.0114 | 0.718 | 2.37 | 2.42 |
| 23 | 72.8 | 0.647 | 0.00985 | 0.343 | 0.00807 | 0.953 | 2.42 | 2.39 |
| 24 | 77.5 | 0.561 | 0.00713 | 0.432 | 0.00993 | 0.976 | 2.33 | 2.39 |
| 25 | 84.6 | 0.562 | 0.00585 | 0.432 | 0.0121 | 0.935 | 2.31 | 2.41 |
| 26 | 84.9 | 0.435 | 0.00404 | 0.561 | 0.0171 | 0.686 | 2.13 | 2.42 |
| 27 | 64.3 | 0.346 | 0.00140 | 0.652 | 0.0278 | 0.222 | 1.51 | 2.36 |

## h. Anomalies

- the mask needs a scale of 36.9 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.501
- validation_kl ends +8.1% above its best (step 650)
