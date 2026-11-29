# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr1e-05-K3584-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr1e-05-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 1e-05
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 1e-05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 3526 against K 3584, -1.6%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.43% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.361 against train_kl_window_mean 0.381 over the last 10% of steps (-5.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.383 | 0.405 [-5.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.355 | 0.380 [-6.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.351 | 0.380 [-7.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3526 | 3584 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 210: spike: one training batch at 1.35 nats against a mean of 0.627 before it
- step 450: selection numbers at 90% of their final movement
- step 650: correction_update_to_weight_ratio under 1e-4 from here on
- step 1550: spike: one training batch at 0.910 nats against a mean of 0.434 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 5000: best validation_kl on the probe batch: 0.351 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0452) from here on
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.735 | 0 | 0 |
| 10 | 2.47 | 2.73 | 3510 | 0.0215 | 0.000867 | 0.738 | 0.0313 | 0.000208 |
| 20 | 1.78 | 2.24 | 3960 | 0.392 | 0.00255 | 0.722 | 0.104 | 0.000689 |
| 40 | 1.11 | 1.35 | 4780 | 1.11 | 0.00689 | 0.660 | 0.267 | 0.00153 |
| 60 | 0.801 | 1.00 | 4760 | 1.85 | 0.0124 | 0.663 | 0.406 | 0.00212 |
| 120 | 0.625 | 0.653 | 4480 | 4.02 | 0.0669 | 0.667 | 0.736 | 0.00340 |
| 220 | 0.610 | 0.747 | 3510 | 4.78 | 0.210 | 0.664 | 1.09 | 0.00473 |
| 420 | 0.563 | 0.621 | 3310 | 3.99 | 0.270 | 0.648 | 1.59 | 0.00612 |
| 800 | 0.481 | 0.511 | 3310 | 1.62 | 0.291 | 0.640 | 2.22 | 0.00721 |
| 1450 | 0.417 | 0.468 | 3580 | 0.205 | 0.281 | 0.635 | 2.98 | 0.00797 |
| 2700 | 0.375 | 0.404 | 3530 | 0.314 | 0.301 | 0.613 | 3.81 | 0.00881 |
| 5000 | 0.351 | 0.377 | 3530 | 0.0452 | 0.303 | 0.599 | 4.15 | 0.00921 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 95.2 | 0.643 | 0.0953 | 0.262 | 0.0533 | 0.144 | 0.357 | 0.331 |
| 1 | 98.2 | 0.477 | 0.0989 | 0.424 | 0.0367 | 0.187 | 0.522 | 0.501 |
| 2 | 93.9 | 0.624 | 0.102 | 0.274 | 0.0439 | 0.251 | 0.632 | 0.559 |
| 3 | 88.3 | 0.532 | 0.0801 | 0.387 | 0.0494 | 0.290 | 0.603 | 0.595 |
| 4 | 87.9 | 0.667 | 0.0907 | 0.242 | 0.0545 | 0.309 | 0.692 | 0.593 |
| 5 | 98.2 | 0.730 | 0.0871 | 0.183 | 0.0534 | 0.274 | 0.657 | 0.602 |
| 6 | 101 | 0.763 | 0.0847 | 0.153 | 0.0492 | 0.293 | 0.711 | 0.635 |
| 7 | 75.0 | 0.742 | 0.0859 | 0.172 | 0.0434 | 0.328 | 0.701 | 0.661 |
| 8 | 86.6 | 0.762 | 0.0794 | 0.159 | 0.0373 | 0.322 | 0.734 | 0.681 |
| 9 | 82.3 | 0.708 | 0.0709 | 0.222 | 0.0356 | 0.254 | 0.723 | 0.708 |
| 10 | 97.8 | 0.606 | 0.0549 | 0.339 | 0.0339 | 0.218 | 0.748 | 0.734 |
| 11 | 86.6 | 0.731 | 0.0629 | 0.207 | 0.0298 | 0.212 | 0.701 | 0.739 |
| 12 | 83.2 | 0.747 | 0.0698 | 0.184 | 0.0278 | 0.218 | 0.723 | 0.765 |
| 13 | 85.5 | 0.750 | 0.0672 | 0.183 | 0.0226 | 0.241 | 0.739 | 0.778 |
| 14 | 99.7 | 0.780 | 0.0592 | 0.160 | 0.0189 | 0.235 | 0.756 | 0.794 |
| 15 | 106 | 0.737 | 0.0559 | 0.208 | 0.0203 | 0.219 | 0.818 | 0.856 |
| 16 | 191 | 0.825 | 0.0300 | 0.146 | 0.0222 | 0.181 | 0.946 | 0.887 |
| 17 | 133 | 0.748 | 0.0227 | 0.230 | 0.0156 | 0.204 | 0.957 | 0.868 |
| 18 | 145 | 0.759 | 0.0193 | 0.222 | 0.0146 | 0.210 | 0.929 | 0.889 |
| 19 | 169 | 0.768 | 0.0124 | 0.220 | 0.0147 | 0.202 | 0.927 | 0.886 |
| 20 | 156 | 0.704 | 0.00923 | 0.286 | 0.0104 | 0.230 | 0.937 | 0.931 |
| 21 | 160 | 0.705 | 0.00694 | 0.288 | 0.00767 | 0.301 | 0.927 | 0.927 |
| 22 | 162 | 0.665 | 0.00552 | 0.329 | 0.00502 | 0.506 | 0.925 | 0.938 |
| 23 | 173 | 0.671 | 0.00484 | 0.324 | 0.00338 | 0.660 | 0.938 | 0.919 |
| 24 | 182 | 0.589 | 0.00347 | 0.408 | 0.00433 | 0.650 | 0.903 | 0.913 |
| 25 | 203 | 0.601 | 0.00274 | 0.396 | 0.00510 | 0.601 | 0.899 | 0.919 |
| 26 | 215 | 0.491 | 0.00185 | 0.507 | 0.00762 | 0.459 | 0.845 | 0.929 |
| 27 | 173 | 0.373 | 0.000616 | 0.626 | 0.00749 | 0.292 | 0.600 | 0.919 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
