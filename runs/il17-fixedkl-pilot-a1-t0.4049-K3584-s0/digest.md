# Digest: il17-fixedkl-pilot-a1-t0.4049-K3584-s0

## a. Header

- run: il17-fixedkl-pilot-a1-t0.4049-K3584-s0
- parent: il17-fixedkl-pilot-a1-t0.4049-K3584-s42
- git commit: f81c4cacd1
- model: Qwen/Qwen3-1.7B; K = nan neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 (data order 0) in place of 42; attempt 1's controller at the 128-a-layer target (0.4049) on Qwen3-1.7B, unchanged
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seed 42 passed at this target. On Qwen3-0.6B the 64 target passed on all three seeds and the 128 target missed narrowly
on seeds 0 and 1; Qwen3-1.7B landed nearer step 2's count than Qwen3-0.6B did.

**Predictions**

- pass: validation KL within 2% of 0.4049 (0.3968 to 0.4130) and the count within 10% of step 2's 94.5 a layer
  (85.0 to 104.0)
- the count rises above its start early and comes down, as on seed 42

## c. Health flags

- reached the count: no (active_count 2601 against K nan, +nan%)
- NaN or spike: yes (0 non-finite values, 14 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.70% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.387 against train_kl_window_mean 0.406 over the last 10% of steps (-4.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.413 | 0.405 [+2.1%] | - | 0.409 [+1.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 6.88 | 0.380 [+1711.4%] | - | 6.71 [+2.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.390 | 0.380 [+2.7%] | - | 0.372 [+4.8%] |
| active_count, final step (neurons per token; nearer K is better) | 2601 | 3584 | - | 2477 |
| trained numbers (count) | 235110400 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 550: best validation_kl on the probe batch: 0.347 nats
- step 2100: spike: one training batch at 2.13 nats against a mean of 0.410 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 2900: output_share_from_bypass at 90% of its final value
- step 2950: spike: one training batch at 3.38 nats against a mean of 0.404 before it
- step 3500: correction_update_to_weight_ratio under 1e-4 from here on
- step 4150: spike: one training batch at 1.62 nats against a mean of 0.384 before it
- step 4400: selection numbers at 90% of their final movement
- step 5000: multiplier within 1% of its final value (0.000304) from here on
- step 5000: kept set never stops changing (final rate 0.284 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.79 | - | 3310 | - | 0 | 0.00846 | 0 | 0 |
| 10 | 2.09 | 2.85 | 3640 | 0 | 0.000849 | 0.00768 | 0.0808 | 0.000472 |
| 20 | 1.35 | 1.68 | 4560 | 0 | 0.00230 | 0.00614 | 0.232 | 0.00128 |
| 40 | 0.808 | 1.07 | 4940 | 0 | 0.00580 | 0.00567 | 0.512 | 0.00238 |
| 60 | 0.640 | 0.897 | 5340 | 0 | 0.00966 | 0.00524 | 0.809 | 0.00329 |
| 120 | 0.478 | 0.570 | 5780 | 0 | 0.0208 | 0.00484 | 1.45 | 0.00452 |
| 220 | 0.421 | 0.469 | 6000 | 0 | 0.0348 | 0.00467 | 2.21 | 0.00539 |
| 420 | 0.392 | 0.391 | 6170 | 3.46e-06 | 0.0569 | 0.00454 | 3.33 | 0.00630 |
| 800 | 0.348 | 0.378 | 5690 | 0.000102 | 0.0760 | 0.00492 | 4.96 | 0.00764 |
| 1450 | 0.401 | 0.427 | 3630 | 0.000107 | 0.240 | 0.00771 | 7.04 | 0.0102 |
| 2700 | 0.357 | 0.373 | 3700 | 5.85e-05 | 0.270 | 0.00756 | 9.40 | 0.0119 |
| 5000 | 0.390 | 0.428 | 2600 | 0.000304 | 0.450 | 0.0108 | 10.1 | 0.0134 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 69.2 | 0.611 | 0.135 | 0.254 | 0.0599 | 0.254 | 0.847 | 0.811 |
| 1 | 64.0 | 0.458 | 0.143 | 0.399 | 0.0448 | 0.331 | 1.38 | 1.27 |
| 2 | 62.8 | 0.592 | 0.152 | 0.256 | 0.0522 | 0.412 | 1.70 | 1.44 |
| 3 | 61.0 | 0.524 | 0.116 | 0.360 | 0.0570 | 0.443 | 1.72 | 1.49 |
| 4 | 62.7 | 0.655 | 0.127 | 0.218 | 0.0531 | 0.484 | 1.79 | 1.50 |
| 5 | 77.6 | 0.713 | 0.120 | 0.167 | 0.0558 | 0.450 | 1.66 | 1.51 |
| 6 | 80.7 | 0.745 | 0.116 | 0.139 | 0.0538 | 0.494 | 1.88 | 1.58 |
| 7 | 61.0 | 0.720 | 0.120 | 0.160 | 0.0440 | 0.513 | 1.83 | 1.62 |
| 8 | 69.7 | 0.740 | 0.111 | 0.149 | 0.0387 | 0.514 | 1.88 | 1.64 |
| 9 | 68.0 | 0.699 | 0.0960 | 0.205 | 0.0391 | 0.423 | 1.93 | 1.68 |
| 10 | 74.2 | 0.605 | 0.0737 | 0.321 | 0.0377 | 0.363 | 1.89 | 1.72 |
| 11 | 63.8 | 0.711 | 0.0872 | 0.202 | 0.0353 | 0.357 | 1.80 | 1.72 |
| 12 | 60.0 | 0.730 | 0.0946 | 0.175 | 0.0327 | 0.369 | 1.80 | 1.76 |
| 13 | 62.9 | 0.738 | 0.0890 | 0.173 | 0.0267 | 0.412 | 1.84 | 1.77 |
| 14 | 71.2 | 0.766 | 0.0794 | 0.155 | 0.0232 | 0.400 | 1.80 | 1.79 |
| 15 | 74.7 | 0.725 | 0.0739 | 0.202 | 0.0245 | 0.372 | 1.87 | 1.87 |
| 16 | 113 | 0.813 | 0.0419 | 0.145 | 0.0428 | 0.232 | 2.04 | 1.91 |
| 17 | 95.0 | 0.748 | 0.0310 | 0.221 | 0.0196 | 0.354 | 2.11 | 1.89 |
| 18 | 100 | 0.757 | 0.0263 | 0.217 | 0.0188 | 0.341 | 2.02 | 1.90 |
| 19 | 107 | 0.767 | 0.0174 | 0.216 | 0.0203 | 0.258 | 2.04 | 1.92 |
| 20 | 108 | 0.710 | 0.0136 | 0.277 | 0.0148 | 0.367 | 2.17 | 2.10 |
| 21 | 117 | 0.713 | 0.0103 | 0.277 | 0.0107 | 0.448 | 2.20 | 2.13 |
| 22 | 129 | 0.672 | 0.00855 | 0.319 | 0.00731 | 0.657 | 2.26 | 2.19 |
| 23 | 142 | 0.678 | 0.00770 | 0.315 | 0.00466 | 0.824 | 2.25 | 2.16 |
| 24 | 147 | 0.595 | 0.00546 | 0.399 | 0.00615 | 0.809 | 2.21 | 2.14 |
| 25 | 160 | 0.603 | 0.00453 | 0.393 | 0.00715 | 0.776 | 2.20 | 2.16 |
| 26 | 163 | 0.486 | 0.00330 | 0.510 | 0.0118 | 0.603 | 2.06 | 2.17 |
| 27 | 135 | 0.401 | 0.00113 | 0.598 | 0.0146 | 0.339 | 1.44 | 2.06 |

## h. Anomalies

- the mask needs a scale of 67.3 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.499
- validation_kl ends +12.6% above its best (step 550)
