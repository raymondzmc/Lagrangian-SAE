# Digest: il06-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42

## a. Header

- run: il06-mask-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 5b2e22ff0f
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction none
- change from the parent: no trained correction: the frozen form's thresholds and multiplier alone, dropped neurons at their mean
- config diff from the parent:
  - trainable.correction: recon_skip -> None
  - trainable.correction_lr: 0.0001 -> None
  - trainable.train: both -> mask

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, E: the frozen form without the correction, against top-k alone and the earlier mask alone.

**Predictions**

- below top-k alone by a wide margin (the mask alone beat top-k alone by 44% to 75% on 26 Nov)
- within 10% of the earlier mask alone, or better: the cut-off units matter less without a correction to train beside
- far above the frozen form with the correction

## c. Health flags

- reached the count: yes (active_count 3551 against K 3584, -0.9%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.33% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.633 against train_kl_window_mean 0.641 over the last 10% of steps (-1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.645 | 0.334 [+93.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.623 | 0.318 [+95.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.633 | 0.318 [+98.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3551 | 3584 | - | - |
| trained numbers (count) | 86016 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 600: spike: one training batch at 1.61 nats against a mean of 0.751 before it
- step 2200: selection numbers at 90% of their final movement
- step 4300: best validation_kl on the probe batch: 0.618 nats
- step 4700: active_count within 1% of K from here on
- step 4950: multiplier within 1% of its final value (0.572) from here on
- step 5000: kept set never stops changing (final rate 0.300 per 100 steps)
- step 5000: spike: one training batch at 1.33 nats against a mean of 0.641 before it

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | - | 0 | 0.751 | 0 |
| 10 | 1.88 | 1.45 | 3740 | 0.129 | 0.00107 | 0.751 | 0 |
| 20 | 1.87 | 1.48 | 3760 | 0.134 | 0.00345 | 0.750 | 0 |
| 40 | 1.80 | 1.55 | 3840 | 0.186 | 0.0117 | 0.749 | 0 |
| 60 | 1.69 | 1.23 | 3910 | 0.304 | 0.0233 | 0.743 | 0 |
| 120 | 1.38 | 0.938 | 4130 | 1.01 | 0.0660 | 0.703 | 0 |
| 220 | 0.915 | 0.850 | 3620 | 1.52 | 0.126 | 0.665 | 0 |
| 420 | 0.761 | 0.751 | 3530 | 1.43 | 0.185 | 0.609 | 0 |
| 800 | 0.692 | 0.712 | 3530 | 1.12 | 0.246 | 0.558 | 0 |
| 1450 | 0.650 | 0.672 | 3530 | 0.783 | 0.302 | 0.523 | 0 |
| 2700 | 0.642 | 0.657 | 3520 | 0.660 | 0.350 | 0.504 | 0 |
| 5000 | 0.633 | 0.659 | 3550 | 0.572 | 0.373 | 0.495 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start |
|---|---|---|---|---|---|---|
| 0 | 158 | 0.711 | 0 | 0.289 | 0.0686 | 0.181 |
| 1 | 122 | 0.580 | 0 | 0.420 | 0.0509 | 0.265 |
| 2 | 117 | 0.613 | 0 | 0.387 | 0.0613 | 0.259 |
| 3 | 113 | 0.652 | 0 | 0.348 | 0.0551 | 0.281 |
| 4 | 113 | 0.735 | 0 | 0.265 | 0.0550 | 0.276 |
| 5 | 116 | 0.762 | 0 | 0.238 | 0.0499 | 0.273 |
| 6 | 108 | 0.821 | 0 | 0.179 | 0.0491 | 0.295 |
| 7 | 90.2 | 0.792 | 0 | 0.208 | 0.0384 | 0.340 |
| 8 | 80.5 | 0.794 | 0 | 0.206 | 0.0324 | 0.395 |
| 9 | 89.4 | 0.758 | 0 | 0.242 | 0.0294 | 0.397 |
| 10 | 107 | 0.681 | 0 | 0.319 | 0.0281 | 0.401 |
| 11 | 99.0 | 0.772 | 0 | 0.228 | 0.0268 | 0.389 |
| 12 | 94.1 | 0.757 | 0 | 0.243 | 0.0247 | 0.404 |
| 13 | 90.1 | 0.766 | 0 | 0.234 | 0.0215 | 0.463 |
| 14 | 108 | 0.781 | 0 | 0.219 | 0.0205 | 0.465 |
| 15 | 135 | 0.732 | 0 | 0.268 | 0.0223 | 0.452 |
| 16 | 213 | 0.809 | 0 | 0.191 | 0.0246 | 0.387 |
| 17 | 162 | 0.755 | 0 | 0.245 | 0.0184 | 0.399 |
| 18 | 173 | 0.767 | 0 | 0.233 | 0.0194 | 0.397 |
| 19 | 207 | 0.745 | 0 | 0.255 | 0.0204 | 0.396 |
| 20 | 189 | 0.678 | 0 | 0.322 | 0.0168 | 0.356 |
| 21 | 161 | 0.627 | 0 | 0.373 | 0.0132 | 0.309 |
| 22 | 123 | 0.567 | 0 | 0.433 | 0.00964 | 0.374 |
| 23 | 110 | 0.582 | 0 | 0.418 | 0.00737 | 0.504 |
| 24 | 108 | 0.509 | 0 | 0.491 | 0.00684 | 0.554 |
| 25 | 120 | 0.535 | 0 | 0.465 | 0.00706 | 0.492 |
| 26 | 142 | 0.548 | 0 | 0.452 | 0.0104 | 0.321 |
| 27 | 105 | 0.312 | 0 | 0.688 | 0.00991 | 0.421 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
