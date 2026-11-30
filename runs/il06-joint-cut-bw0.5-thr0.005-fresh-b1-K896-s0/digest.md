# Digest: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s0

## a. Header

- run: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s0
- parent: il06-joint-cut-bw0.5-thr0.005-fresh-b1-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the frozen form, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 888.7 against K 896.0, -0.8%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.79% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.447 against train_kl_window_mean 0.465 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.462 | 0.549 [-15.8%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.441 | 0.539 [-18.2%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.445 | 0.539 [-17.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 888.7 | 896.0 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 280: spike: one training batch at 1.90 nats against a mean of 0.821 before it
- step 1300: selection numbers at 90% of their final movement
- step 1500: spike: one training batch at 1.53 nats against a mean of 0.641 before it
- step 2000: output_share_from_bypass at 90% of its final value
- step 2100: spike: one training batch at 1.24 nats against a mean of 0.577 before it
- step 2350: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 4150: active_count within 1% of K from here on
- step 4700: best validation_kl on the probe batch: 0.442 nats
- step 5000: multiplier within 1% of its final value (0.0796) from here on
- step 5000: kept set never stops changing (final rate 0.234 per 100 steps)
- step 5000: correction_update_to_weight_ratio under 1e-4 from here on

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.45 | - | 1020 | - | 0 | 0.617 | 0 | 0 |
| 10 | 2.99 | 3.45 | 1230 | 0.414 | 0.000862 | 0.618 | 0.153 | 0.00364 |
| 20 | 2.20 | 2.36 | 1380 | 1.06 | 0.00246 | 0.582 | 0.404 | 0.00854 |
| 40 | 1.25 | 1.33 | 1430 | 2.16 | 0.00856 | 0.574 | 0.855 | 0.0158 |
| 60 | 0.984 | 1.04 | 1290 | 3.24 | 0.0272 | 0.613 | 1.22 | 0.0195 |
| 120 | 0.982 | 1.08 | 927 | 3.94 | 0.151 | 0.639 | 2.50 | 0.0270 |
| 220 | 0.826 | 0.835 | 873 | 3.53 | 0.192 | 0.612 | 4.14 | 0.0342 |
| 420 | 0.799 | 0.766 | 870 | 2.73 | 0.221 | 0.614 | 6.74 | 0.0429 |
| 800 | 0.664 | 0.676 | 846 | 1.18 | 0.266 | 0.580 | 9.38 | 0.0504 |
| 1450 | 0.641 | 0.641 | 856 | 0.322 | 0.310 | 0.551 | 12.6 | 0.0590 |
| 2700 | 0.527 | 0.551 | 902 | 0.176 | 0.351 | 0.520 | 16.3 | 0.0685 |
| 5000 | 0.445 | 0.452 | 889 | 0.0796 | 0.342 | 0.472 | 17.4 | 0.0724 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 25.2 | 0.438 | 0.358 | 0.203 | 0.101 | 0.152 | 2.66 | 2.11 |
| 1 | 20.0 | 0.409 | 0.312 | 0.279 | 0.0838 | 0.374 | 2.71 | 2.18 |
| 2 | 18.5 | 0.427 | 0.336 | 0.236 | 0.0891 | 0.443 | 2.95 | 2.49 |
| 3 | 17.9 | 0.509 | 0.274 | 0.217 | 0.0882 | 0.467 | 3.16 | 2.71 |
| 4 | 20.1 | 0.577 | 0.269 | 0.154 | 0.0788 | 0.530 | 3.30 | 2.69 |
| 5 | 20.6 | 0.562 | 0.276 | 0.162 | 0.0767 | 0.488 | 3.26 | 2.61 |
| 6 | 22.0 | 0.618 | 0.266 | 0.116 | 0.0698 | 0.499 | 3.49 | 2.66 |
| 7 | 18.4 | 0.602 | 0.256 | 0.142 | 0.0515 | 0.500 | 3.38 | 2.70 |
| 8 | 17.5 | 0.593 | 0.260 | 0.146 | 0.0475 | 0.460 | 3.33 | 2.68 |
| 9 | 14.7 | 0.559 | 0.248 | 0.193 | 0.0467 | 0.327 | 3.14 | 2.74 |
| 10 | 14.8 | 0.492 | 0.230 | 0.278 | 0.0491 | 0.289 | 3.02 | 2.85 |
| 11 | 12.0 | 0.509 | 0.271 | 0.221 | 0.0413 | 0.283 | 2.97 | 2.88 |
| 12 | 10.7 | 0.503 | 0.275 | 0.222 | 0.0380 | 0.286 | 2.87 | 2.92 |
| 13 | 10.6 | 0.514 | 0.268 | 0.217 | 0.0334 | 0.345 | 2.97 | 3.00 |
| 14 | 12.0 | 0.531 | 0.254 | 0.215 | 0.0334 | 0.295 | 2.96 | 3.02 |
| 15 | 14.3 | 0.511 | 0.222 | 0.266 | 0.0396 | 0.262 | 2.93 | 3.15 |
| 16 | 31.5 | 0.629 | 0.163 | 0.208 | 0.0508 | 0.197 | 3.16 | 3.31 |
| 17 | 27.7 | 0.659 | 0.124 | 0.217 | 0.0376 | 0.228 | 3.42 | 3.38 |
| 18 | 37.1 | 0.662 | 0.119 | 0.219 | 0.0368 | 0.220 | 3.50 | 3.62 |
| 19 | 54.6 | 0.673 | 0.0909 | 0.236 | 0.0406 | 0.270 | 3.47 | 3.84 |
| 20 | 54.8 | 0.646 | 0.0773 | 0.277 | 0.0333 | 0.225 | 3.61 | 3.95 |
| 21 | 56.4 | 0.636 | 0.0582 | 0.306 | 0.0295 | 0.238 | 3.65 | 4.10 |
| 22 | 47.3 | 0.596 | 0.0519 | 0.352 | 0.0239 | 0.269 | 3.71 | 4.10 |
| 23 | 48.2 | 0.617 | 0.0480 | 0.335 | 0.0210 | 0.430 | 3.83 | 4.06 |
| 24 | 53.3 | 0.558 | 0.0377 | 0.405 | 0.0181 | 0.500 | 3.80 | 4.12 |
| 25 | 64.4 | 0.575 | 0.0384 | 0.386 | 0.0190 | 0.478 | 3.91 | 4.26 |
| 26 | 79.8 | 0.580 | 0.0344 | 0.385 | 0.0264 | 0.228 | 3.74 | 4.43 |
| 27 | 64.4 | 0.403 | 0.0143 | 0.582 | 0.0347 | 0.289 | 2.63 | 4.37 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.503
