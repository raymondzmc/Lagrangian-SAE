# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr0.0003-K3584-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr0.0003-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 0.0003
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 0.0003

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 3294 against K 3584, -8.1%)
- NaN or spike: yes (0 non-finite values, 25 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.67% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.553 against train_kl_window_mean 0.580 over the last 10% of steps (-4.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.567 | 0.405 [+40.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.539 | 0.380 [+41.7%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.543 | 0.380 [+42.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3294 | 3584 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 40: best validation_kl on the probe batch: 0.499 nats
- step 60: spike: one training batch at 1.59 nats against a mean of 0.560 before it
- step 190: spike: one training batch at 3.67 nats against a mean of 0.772 before it
- step 280: selection numbers at 90% of their final movement
- step 800: spike: one training batch at 3.07 nats against a mean of 0.955 before it
- step 1050: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0109) from here on
- step 5000: kept set never stops changing (final rate 0.265 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000326)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.735 | 0 | 0 |
| 10 | 1.08 | 1.85 | 5140 | 0.664 | 0.000801 | 0.634 | 0.675 | 0.00266 |
| 20 | 0.722 | 0.833 | 5830 | 1.47 | 0.00204 | 0.579 | 1.54 | 0.00506 |
| 40 | 0.499 | 0.573 | 6390 | 3.20 | 0.00824 | 0.541 | 3.04 | 0.00684 |
| 60 | 0.610 | 0.711 | 6290 | 4.66 | 0.0286 | 0.552 | 5.46 | 0.00883 |
| 120 | 0.634 | 0.647 | 5010 | 7.87 | 0.191 | 0.649 | 12.8 | 0.0133 |
| 220 | 1.10 | 1.27 | 3920 | 9.48 | 0.477 | 0.707 | 25.3 | 0.0292 |
| 420 | 0.973 | 0.935 | 3370 | 9.02 | 0.630 | 0.699 | 34.9 | 0.0324 |
| 800 | 0.910 | 0.975 | 3420 | 7.48 | 0.673 | 0.700 | 49.3 | 0.0377 |
| 1450 | 0.910 | 0.935 | 3380 | 4.10 | 0.699 | 0.694 | 64.0 | 0.0421 |
| 2700 | 0.767 | 0.788 | 3370 | 0.0612 | 0.686 | 0.693 | 78.5 | 0.0446 |
| 5000 | 0.543 | 0.561 | 3290 | 0.0109 | 0.662 | 0.674 | 82.1 | 0.0438 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 71.0 | 0.383 | 0.467 | 0.151 | 0.133 | 0.292 | 10.6 | 9.49 |
| 1 | 94.3 | 0.425 | 0.378 | 0.196 | 0.106 | 0.527 | 12.0 | 8.14 |
| 2 | 96.7 | 0.497 | 0.379 | 0.124 | 0.156 | 0.634 | 13.7 | 9.19 |
| 3 | 90.0 | 0.505 | 0.310 | 0.185 | 0.119 | 0.653 | 13.2 | 9.29 |
| 4 | 91.0 | 0.584 | 0.302 | 0.114 | 0.122 | 0.652 | 14.2 | 9.91 |
| 5 | 121 | 0.619 | 0.284 | 0.0968 | 0.121 | 0.652 | 13.9 | 9.98 |
| 6 | 134 | 0.645 | 0.269 | 0.0863 | 0.102 | 0.673 | 15.0 | 10.3 |
| 7 | 102 | 0.620 | 0.271 | 0.108 | 0.112 | 0.660 | 14.9 | 10.6 |
| 8 | 106 | 0.634 | 0.263 | 0.103 | 0.101 | 0.669 | 15.1 | 10.9 |
| 9 | 101 | 0.623 | 0.231 | 0.146 | 0.0816 | 0.623 | 14.5 | 11.4 |
| 10 | 101 | 0.586 | 0.194 | 0.220 | 0.0929 | 0.589 | 14.4 | 11.9 |
| 11 | 99.2 | 0.657 | 0.207 | 0.136 | 0.0769 | 0.597 | 14.8 | 12.2 |
| 12 | 97.0 | 0.660 | 0.205 | 0.135 | 0.0902 | 0.619 | 15.4 | 12.7 |
| 13 | 99.7 | 0.665 | 0.202 | 0.133 | 0.0700 | 0.668 | 15.7 | 13.0 |
| 14 | 109 | 0.687 | 0.185 | 0.128 | 0.0612 | 0.673 | 15.4 | 13.3 |
| 15 | 109 | 0.680 | 0.160 | 0.160 | 0.0570 | 0.639 | 15.4 | 14.0 |
| 16 | 128 | 0.751 | 0.103 | 0.145 | 0.151 | 0.476 | 15.6 | 14.4 |
| 17 | 116 | 0.740 | 0.0887 | 0.171 | 0.0488 | 0.634 | 15.9 | 14.7 |
| 18 | 123 | 0.755 | 0.0763 | 0.168 | 0.0382 | 0.621 | 16.0 | 15.2 |
| 19 | 120 | 0.773 | 0.0546 | 0.173 | 0.0602 | 0.533 | 16.2 | 15.7 |
| 20 | 120 | 0.726 | 0.0452 | 0.229 | 0.0476 | 0.655 | 17.2 | 17.4 |
| 21 | 131 | 0.715 | 0.0366 | 0.249 | 0.0475 | 0.726 | 17.7 | 17.8 |
| 22 | 148 | 0.677 | 0.0334 | 0.290 | 0.0435 | 0.882 | 18.1 | 18.3 |
| 23 | 158 | 0.641 | 0.0349 | 0.324 | 0.0597 | 0.965 | 18.4 | 18.5 |
| 24 | 160 | 0.548 | 0.0255 | 0.427 | 0.0534 | 0.963 | 18.0 | 18.8 |
| 25 | 170 | 0.546 | 0.0249 | 0.429 | 0.0481 | 0.902 | 18.3 | 19.1 |
| 26 | 162 | 0.386 | 0.0207 | 0.594 | 0.208 | 0.770 | 17.3 | 19.2 |
| 27 | 134 | 0.390 | 0.0111 | 0.598 | 0.780 | 0.579 | 14.1 | 18.5 |

## h. Anomalies

- layer 27 alone costs 0.780 nats, 8.65 times the median layer
- the mask needs a scale of 0.950 on its selection numbers to keep exactly K
- selection gradient is near noise at the end: half-batch sign agreement 0.505
- validation_kl ends +8.8% above its best (step 40)
