# Digest: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42

## a. Header

- run: il17-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K3584-s42
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K3584-s42
- git commit: 8b6677cbfb
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (128 a layer; 20,000 fresh contexts, two half-batches of 2 contexts an update); the correction at 3e-05
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64
  - trainable.correction_lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2, D: the frozen form on Qwen3-1.7B, on the four rates of the correction that both baselines were given (the method's own rate is 1e-4; the result is reported at 1e-4 and at the rate best on validation). Nothing else about the form changes.

**Predictions**

- the count ends within 1% of K (scale at scoring within 1% of 1)
- below top-k with the correction at the same rate; whether by 15% is read only on three seeds (the data-order noise on this model is 4.7%)
- the best rate is 3e-5 or 1e-4, as for top-k
- spike windows at 1e-4 and 3e-4

## c. Health flags

- reached the count: no (active_count 3537 against K 3584, -1.3%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.94% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.319 against train_kl_window_mean 0.352 over the last 10% of steps (-9.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.349 | 0.405 [-13.9%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.314 | 0.380 [-17.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.311 | 0.380 [-18.1%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3537 | 3584 | - | - |
| trained numbers (count) | 235110400 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 310: selection numbers at 90% of their final movement
- step 1750: output_share_from_bypass at 90% of its final value
- step 2050: spike: one training batch at 0.845 nats against a mean of 0.413 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 2950: spike: one training batch at 0.772 nats against a mean of 0.378 before it
- step 3650: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.311 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0280) from here on
- step 5000: kept set never stops changing (final rate 0.246 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 2.82 | - | 3340 | - | 0 | 0.735 | 0 | 0 |
| 10 | 2.06 | 2.59 | 3750 | 0.0887 | 0.000863 | 0.731 | 0.0896 | 0.000565 |
| 20 | 1.36 | 1.75 | 4670 | 0.658 | 0.00238 | 0.667 | 0.256 | 0.00145 |
| 40 | 0.770 | 0.979 | 4990 | 1.55 | 0.00609 | 0.642 | 0.536 | 0.00263 |
| 60 | 0.626 | 0.793 | 5180 | 2.52 | 0.0130 | 0.623 | 0.794 | 0.00350 |
| 120 | 0.528 | 0.558 | 4480 | 4.90 | 0.102 | 0.659 | 1.56 | 0.00511 |
| 220 | 0.543 | 0.635 | 3460 | 5.49 | 0.275 | 0.655 | 2.53 | 0.00696 |
| 420 | 0.513 | 0.540 | 3250 | 4.49 | 0.323 | 0.647 | 3.81 | 0.00868 |
| 800 | 0.459 | 0.481 | 3260 | 1.94 | 0.333 | 0.638 | 5.58 | 0.0101 |
| 1450 | 0.394 | 0.432 | 3540 | 0.0187 | 0.321 | 0.639 | 7.60 | 0.0112 |
| 2700 | 0.350 | 0.383 | 3560 | 0.146 | 0.339 | 0.626 | 9.64 | 0.0125 |
| 5000 | 0.311 | 0.350 | 3540 | 0.0280 | 0.335 | 0.609 | 10.3 | 0.0129 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 91.1 | 0.630 | 0.115 | 0.255 | 0.0506 | 0.160 | 0.719 | 0.654 |
| 1 | 96.8 | 0.467 | 0.135 | 0.398 | 0.0341 | 0.212 | 1.12 | 1.11 |
| 2 | 89.0 | 0.592 | 0.155 | 0.253 | 0.0437 | 0.287 | 1.74 | 1.46 |
| 3 | 84.0 | 0.521 | 0.116 | 0.362 | 0.0505 | 0.330 | 1.68 | 1.54 |
| 4 | 83.3 | 0.646 | 0.130 | 0.224 | 0.0517 | 0.355 | 1.82 | 1.53 |
| 5 | 96.2 | 0.708 | 0.124 | 0.169 | 0.0505 | 0.321 | 1.74 | 1.53 |
| 6 | 101 | 0.741 | 0.119 | 0.140 | 0.0487 | 0.350 | 1.89 | 1.59 |
| 7 | 76.3 | 0.722 | 0.119 | 0.159 | 0.0421 | 0.376 | 1.85 | 1.64 |
| 8 | 89.1 | 0.745 | 0.110 | 0.145 | 0.0359 | 0.373 | 1.95 | 1.66 |
| 9 | 86.5 | 0.703 | 0.0948 | 0.202 | 0.0362 | 0.295 | 1.84 | 1.70 |
| 10 | 99.7 | 0.610 | 0.0740 | 0.316 | 0.0351 | 0.253 | 1.89 | 1.75 |
| 11 | 89.1 | 0.721 | 0.0854 | 0.193 | 0.0313 | 0.243 | 1.85 | 1.76 |
| 12 | 86.8 | 0.741 | 0.0889 | 0.170 | 0.0285 | 0.253 | 1.88 | 1.80 |
| 13 | 88.8 | 0.743 | 0.0872 | 0.169 | 0.0234 | 0.280 | 1.90 | 1.83 |
| 14 | 103 | 0.772 | 0.0780 | 0.150 | 0.0201 | 0.268 | 1.82 | 1.86 |
| 15 | 108 | 0.732 | 0.0730 | 0.195 | 0.0214 | 0.248 | 1.89 | 1.95 |
| 16 | 183 | 0.818 | 0.0397 | 0.143 | 0.0243 | 0.172 | 2.10 | 2.02 |
| 17 | 130 | 0.750 | 0.0307 | 0.219 | 0.0163 | 0.231 | 2.16 | 2.01 |
| 18 | 142 | 0.762 | 0.0259 | 0.212 | 0.0154 | 0.231 | 2.14 | 2.05 |
| 19 | 163 | 0.774 | 0.0172 | 0.209 | 0.0160 | 0.206 | 2.14 | 2.08 |
| 20 | 152 | 0.716 | 0.0129 | 0.271 | 0.0113 | 0.263 | 2.22 | 2.21 |
| 21 | 158 | 0.719 | 0.00996 | 0.271 | 0.00882 | 0.346 | 2.26 | 2.23 |
| 22 | 167 | 0.680 | 0.00803 | 0.312 | 0.00528 | 0.545 | 2.28 | 2.27 |
| 23 | 180 | 0.686 | 0.00732 | 0.306 | 0.00384 | 0.689 | 2.32 | 2.25 |
| 24 | 188 | 0.608 | 0.00518 | 0.387 | 0.00508 | 0.675 | 2.26 | 2.24 |
| 25 | 211 | 0.617 | 0.00424 | 0.379 | 0.00549 | 0.624 | 2.27 | 2.26 |
| 26 | 218 | 0.499 | 0.00322 | 0.498 | 0.00930 | 0.488 | 2.12 | 2.25 |
| 27 | 174 | 0.405 | 0.00108 | 0.594 | 0.0111 | 0.314 | 1.52 | 2.17 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.502
