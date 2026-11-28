# Digest: il06-joint-cut-thr0.005-fresh-b4-K1792-s42

## a. Header

- run: il06-joint-cut-thr0.005-fresh-b4-K1792-s42
- parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
- git commit: d2b8af96bc
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind threshold; correction recon_skip
- change from the parent: 160,000 contexts in place of 40,000, every context read once
- config diff from the parent:
  - optim.train_contexts: 40000 -> 160000
  - trainable.mask.average_from_step: 4750 -> 19000

## b. Hypothesis and predictions

**Hypothesis**

B5 showed the old joint arm's lead over the baseline is the same at every length. The kept form has only been seen at 40,000 contexts; this is its point at four times the tokens. The baseline at 160,000 contexts is at 0.3510 (rate 1e-4) and the old joint arm at 0.3125.

**Predictions**

- 15% or more below the baseline at 160,000 contexts: under 0.2984
- below the old joint arm at 160,000 contexts (0.3125) by about the 5.9% seen at 40,000
- if its lead over the baseline falls under 12%, the kept form's gain at 40,000 contexts was partly a faster start (it starts at magnitude ranking)

## c. Health flags

- reached the count: yes (active_count 1789 against K 1792, -0.2%)
- NaN or spike: yes (0 non-finite values, 17 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.36% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.289 against train_kl_window_mean 0.296 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.294 | 0.351 [-16.1%] | - | 0.312 [-5.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.284 | 0.343 [-17.1%] | - | 0.307 [-7.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.284 | 0.343 [-17.1%] | - | 0.307 [-7.4%] |
| active_count, final step (neurons per token; nearer K is better) | 1789 | 1792 | - | 1794 |
| trained numbers (count) | 58834944 | 58748928 | - | 58834944 |
| training steps (count) | 20000 | 20000 | - | 20000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1000: spike: one training batch at 1.33 nats against a mean of 0.537 before it
- step 3350: selection numbers at 90% of their final movement
- step 7150: spike: one training batch at 1.31 nats against a mean of 0.419 before it
- step 8100: output_share_from_bypass at 90% of its final value
- step 8350: re-mixing matrix at 90% of its final change
- step 8850: bypass matrix at 90% of its final norm
- step 17300: spike: one training batch at 0.819 nats against a mean of 0.307 before it
- step 19100: correction_update_to_weight_ratio under 1e-4 from here on
- step 19850: best validation_kl on the probe batch: 0.283 nats
- step 19900: active_count within 1% of K from here on
- step 20000: multiplier within 1% of its final value (0.123) from here on
- step 20000: kept set never stops changing (final rate 0.180 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | - | 0 | 0.673 | 0 | 0 |
| 10 | 2.27 | 2.06 | 2440 | 0.395 | 0.000865 | 0.642 | 0.172 | 0.00363 |
| 20 | 1.59 | 1.39 | 2520 | 0.843 | 0.00231 | 0.637 | 0.422 | 0.00834 |
| 50 | 0.733 | 0.782 | 2470 | 2.06 | 0.0106 | 0.651 | 1.04 | 0.0156 |
| 100 | 0.655 | 0.684 | 2050 | 3.30 | 0.0770 | 0.677 | 2.15 | 0.0216 |
| 210 | 0.636 | 0.659 | 1710 | 3.17 | 0.168 | 0.648 | 4.26 | 0.0303 |
| 450 | 0.617 | 0.626 | 1690 | 2.62 | 0.262 | 0.641 | 7.75 | 0.0413 |
| 950 | 0.526 | 0.537 | 1720 | 1.08 | 0.283 | 0.620 | 11.1 | 0.0489 |
| 2050 | 0.501 | 0.524 | 1770 | 0.202 | 0.364 | 0.600 | 17.0 | 0.0647 |
| 4350 | 0.457 | 0.465 | 1790 | 0.206 | 0.446 | 0.565 | 25.0 | 0.0822 |
| 9350 | 0.364 | 0.385 | 1780 | 0.127 | 0.494 | 0.522 | 33.7 | 0.101 |
| 20000 | 0.284 | 0.299 | 1790 | 0.123 | 0.466 | 0.460 | 36.2 | 0.109 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 50.6 | 0.365 | 0.472 | 0.163 | 0.138 | 0.220 | 6.85 | 4.35 |
| 1 | 26.5 | 0.377 | 0.427 | 0.196 | 0.121 | 0.654 | 6.76 | 4.66 |
| 2 | 29.3 | 0.395 | 0.427 | 0.178 | 0.111 | 0.680 | 7.11 | 4.93 |
| 3 | 28.5 | 0.469 | 0.378 | 0.153 | 0.105 | 0.677 | 7.06 | 5.38 |
| 4 | 28.6 | 0.531 | 0.348 | 0.120 | 0.0971 | 0.754 | 6.85 | 5.62 |
| 5 | 33.8 | 0.506 | 0.361 | 0.133 | 0.0905 | 0.669 | 7.19 | 5.55 |
| 6 | 35.7 | 0.545 | 0.364 | 0.0906 | 0.0866 | 0.673 | 7.37 | 5.77 |
| 7 | 31.2 | 0.544 | 0.343 | 0.114 | 0.0640 | 0.701 | 7.46 | 5.82 |
| 8 | 31.5 | 0.529 | 0.352 | 0.119 | 0.0583 | 0.646 | 7.55 | 5.83 |
| 9 | 30.3 | 0.517 | 0.329 | 0.154 | 0.0562 | 0.467 | 7.27 | 5.99 |
| 10 | 32.3 | 0.477 | 0.308 | 0.216 | 0.0532 | 0.376 | 7.05 | 6.16 |
| 11 | 29.9 | 0.497 | 0.339 | 0.165 | 0.0468 | 0.376 | 7.31 | 6.34 |
| 12 | 28.1 | 0.491 | 0.340 | 0.169 | 0.0408 | 0.385 | 7.42 | 6.52 |
| 13 | 26.9 | 0.491 | 0.346 | 0.164 | 0.0385 | 0.443 | 7.43 | 6.71 |
| 14 | 33.4 | 0.513 | 0.323 | 0.163 | 0.0406 | 0.408 | 7.37 | 6.88 |
| 15 | 39.8 | 0.491 | 0.292 | 0.217 | 0.0557 | 0.366 | 7.23 | 7.11 |
| 16 | 75.8 | 0.584 | 0.232 | 0.184 | 0.0481 | 0.290 | 6.73 | 7.51 |
| 17 | 68.1 | 0.652 | 0.176 | 0.172 | 0.0386 | 0.317 | 6.96 | 7.55 |
| 18 | 95.2 | 0.659 | 0.167 | 0.174 | 0.0348 | 0.311 | 6.87 | 7.78 |
| 19 | 135 | 0.680 | 0.130 | 0.190 | 0.0341 | 0.367 | 6.54 | 8.02 |
| 20 | 124 | 0.660 | 0.110 | 0.230 | 0.0275 | 0.315 | 6.29 | 7.92 |
| 21 | 125 | 0.654 | 0.0803 | 0.265 | 0.0245 | 0.314 | 6.17 | 7.83 |
| 22 | 93.0 | 0.617 | 0.0752 | 0.308 | 0.0207 | 0.361 | 6.11 | 7.49 |
| 23 | 83.6 | 0.631 | 0.0710 | 0.298 | 0.0192 | 0.542 | 6.32 | 7.30 |
| 24 | 89.8 | 0.581 | 0.0580 | 0.361 | 0.0163 | 0.614 | 6.34 | 7.35 |
| 25 | 112 | 0.602 | 0.0661 | 0.332 | 0.0169 | 0.555 | 6.37 | 7.70 |
| 26 | 156 | 0.599 | 0.0584 | 0.342 | 0.0265 | 0.282 | 6.05 | 8.25 |
| 27 | 114 | 0.365 | 0.0298 | 0.606 | 0.136 | 0.301 | 5.09 | 8.28 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.500
