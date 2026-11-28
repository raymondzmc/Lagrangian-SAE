# Digest: il17-cutoff-rcorr-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr3e-05-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: an untrained magnitude cut-off per layer (64 neurons a token on average, the count free to vary by token) in place of the same count at every token
- config diff from the parent:
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.initial_active: (absent) -> 1792.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> (absent)
  - trainable.mask.kind: topk_layer -> threshold
  - trainable.mask.per: (absent) -> neuron
  - trainable.mask.score: magnitude -> (absent)
  - trainable.mask.seed: 0 -> (absent)
  - trainable.mask.units: (absent) -> layer_cut

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline on Qwen3-1.7B, on the four rates top-k was given (its grid was extended down to 1e-5). 20,000 fresh contexts, two half-batches of 2 contexts an update. No trained selection.

**Predictions**

- below top-k at the same rate by 5% to 10% (top-k: 64 a layer 0.5689, 0.5480, 0.6673 and 128 a layer 0.4049, 0.4363, 0.5933 at 3e-5, 1e-4, 3e-4)
- the best rate is the one that is best for top-k at this count (1e-4 or 3e-5 at 64; 3e-5 or 1e-5 at 128)
- spike windows at 1e-4 and 3e-4, none at 3e-5 and 1e-5
- still improving at the end (under-trained)

## c. Health flags

- reached the count: no (active_count 3508 against K 1792, +95.7%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.25% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.366 against train_kl_window_mean 0.391 over the last 10% of steps (-6.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.579 | 0.548 [+5.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.559 | 0.510 [+9.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.354 | 0.510 [-30.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3508 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1450: spike: one training batch at 0.967 nats against a mean of 0.475 before it
- step 2050: spike: one training batch at 0.918 nats against a mean of 0.444 before it
- step 2250: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2700: bypass matrix at 90% of its final norm
- step 3550: correction_update_to_weight_ratio under 1e-4 from here on
- step 3650: spike: one training batch at 0.994 nats against a mean of 0.403 before it
- step 5000: best validation_kl on the probe batch: 0.354 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.242 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 4.25 | 4.85 | 1630 | 0.710 | 0.0837 | 0.000560 |
| 20 | 3.28 | 3.59 | 2000 | 0.692 | 0.215 | 0.00139 |
| 40 | 1.84 | 2.01 | 2710 | 0.590 | 0.516 | 0.00297 |
| 60 | 1.12 | 1.35 | 2920 | 0.557 | 0.761 | 0.00400 |
| 120 | 0.724 | 0.770 | 3310 | 0.504 | 1.34 | 0.00521 |
| 220 | 0.616 | 0.690 | 3380 | 0.494 | 2.02 | 0.00600 |
| 420 | 0.557 | 0.587 | 3430 | 0.489 | 3.02 | 0.00711 |
| 800 | 0.486 | 0.515 | 3460 | 0.487 | 4.48 | 0.00835 |
| 1450 | 0.449 | 0.473 | 3620 | 0.473 | 6.39 | 0.00970 |
| 2700 | 0.387 | 0.412 | 3630 | 0.469 | 8.32 | 0.0110 |
| 5000 | 0.354 | 0.387 | 3510 | 0.480 | 9.02 | 0.0118 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.1 | 0.623 | 0.115 | 0.262 | 0.0658 | 0.437 | 0.413 |
| 1 | 87.2 | 0.471 | 0.114 | 0.415 | 0.0420 | 0.811 | 0.740 |
| 2 | 89.9 | 0.603 | 0.136 | 0.261 | 0.0441 | 1.35 | 1.09 |
| 3 | 93.9 | 0.528 | 0.103 | 0.369 | 0.0491 | 1.41 | 1.20 |
| 4 | 108 | 0.659 | 0.113 | 0.228 | 0.0503 | 1.52 | 1.16 |
| 5 | 98.6 | 0.724 | 0.105 | 0.171 | 0.0537 | 1.41 | 1.14 |
| 6 | 109 | 0.757 | 0.101 | 0.142 | 0.0489 | 1.54 | 1.20 |
| 7 | 90.9 | 0.736 | 0.103 | 0.160 | 0.0438 | 1.54 | 1.24 |
| 8 | 97.0 | 0.761 | 0.0925 | 0.147 | 0.0374 | 1.59 | 1.23 |
| 9 | 84.1 | 0.711 | 0.0806 | 0.208 | 0.0385 | 1.48 | 1.25 |
| 10 | 86.6 | 0.611 | 0.0628 | 0.326 | 0.0383 | 1.47 | 1.28 |
| 11 | 83.3 | 0.730 | 0.0718 | 0.198 | 0.0336 | 1.47 | 1.31 |
| 12 | 87.7 | 0.752 | 0.0738 | 0.174 | 0.0298 | 1.47 | 1.30 |
| 13 | 93.0 | 0.756 | 0.0703 | 0.173 | 0.0234 | 1.51 | 1.33 |
| 14 | 101 | 0.781 | 0.0623 | 0.157 | 0.0211 | 1.58 | 1.36 |
| 15 | 97.9 | 0.733 | 0.0622 | 0.205 | 0.0218 | 1.62 | 1.54 |
| 16 | 117 | 0.807 | 0.0374 | 0.155 | 0.0333 | 1.90 | 1.70 |
| 17 | 106 | 0.741 | 0.0276 | 0.231 | 0.0184 | 1.94 | 1.65 |
| 18 | 114 | 0.750 | 0.0234 | 0.227 | 0.0172 | 1.91 | 1.71 |
| 19 | 110 | 0.757 | 0.0162 | 0.227 | 0.0208 | 1.94 | 1.75 |
| 20 | 123 | 0.696 | 0.0132 | 0.291 | 0.0133 | 2.14 | 2.04 |
| 21 | 150 | 0.701 | 0.0100 | 0.289 | 0.00904 | 2.18 | 2.07 |
| 22 | 192 | 0.663 | 0.00828 | 0.329 | 0.00490 | 2.23 | 2.15 |
| 23 | 223 | 0.671 | 0.00741 | 0.321 | 0.00326 | 2.28 | 2.11 |
| 24 | 246 | 0.590 | 0.00544 | 0.405 | 0.00374 | 2.15 | 2.11 |
| 25 | 282 | 0.602 | 0.00448 | 0.394 | 0.00422 | 2.17 | 2.14 |
| 26 | 260 | 0.483 | 0.00352 | 0.513 | 0.0120 | 2.00 | 2.15 |
| 27 | 120 | 0.401 | 0.00100 | 0.598 | 0.0205 | 1.24 | 1.97 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [23, 24, 25, 26]
- the mask needs a scale of 1.44 on its selection numbers to keep exactly K
