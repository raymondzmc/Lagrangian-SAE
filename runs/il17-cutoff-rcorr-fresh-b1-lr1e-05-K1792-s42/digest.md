# Digest: il17-cutoff-rcorr-fresh-b1-lr1e-05-K1792-s42

## a. Header

- run: il17-cutoff-rcorr-fresh-b1-lr1e-05-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: a2eebf27f0
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: an untrained magnitude cut-off per layer (64 neurons a token on average, the count free to vary by token) in place of the same count at every token; the correction's rate is 1e-05 in place of 3e-05
- config diff from the parent:
  - optim.lr: 3e-05 -> 1e-05
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.initial_active: (absent) -> 1792.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> (absent)
  - trainable.mask.kind: topk_layer -> threshold
  - trainable.mask.per: (absent) -> neuron
  - trainable.mask.score: magnitude -> (absent)
  - ... and 2 more keys

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline on Qwen3-1.7B, on the four rates top-k was given (its grid was extended down to 1e-5). 20,000 fresh contexts, two half-batches of 2 contexts an update. No trained selection.

**Predictions**

- below top-k at the same rate by 5% to 10% (top-k: 64 a layer 0.5689, 0.5480, 0.6673 and 128 a layer 0.4049, 0.4363, 0.5933 at 3e-5, 1e-4, 3e-4)
- the best rate is the one that is best for top-k at this count (1e-4 or 3e-5 at 64; 3e-5 or 1e-5 at 128)
- spike windows at 1e-4 and 3e-4, none at 3e-5 and 1e-5
- still improving at the end (under-trained)

## c. Health flags

- reached the count: no (active_count 3354 against K 1792, +87.2%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.02% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.434 against train_kl_window_mean 0.442 over the last 10% of steps (-1.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.649 | 0.548 [+18.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.604 | 0.510 [+18.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.428 | 0.510 [-16.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3354 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 10: correction_update_to_weight_ratio under 1e-4 from here on
- step 180: spike: one training batch at 1.76 nats against a mean of 0.820 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2900: bypass matrix at 90% of its final norm
- step 3750: best validation_kl on the probe batch: 0.426 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 4.46 | 5.03 | 1600 | 0.711 | 0.0274 | 0.000190 |
| 20 | 3.97 | 4.06 | 1750 | 0.716 | 0.0828 | 0.000594 |
| 40 | 2.78 | 2.85 | 2290 | 0.649 | 0.246 | 0.00167 |
| 60 | 1.84 | 2.07 | 2610 | 0.605 | 0.402 | 0.00252 |
| 120 | 0.952 | 1.16 | 3040 | 0.536 | 0.720 | 0.00402 |
| 220 | 0.720 | 0.890 | 3220 | 0.507 | 1.02 | 0.00488 |
| 420 | 0.613 | 0.705 | 3360 | 0.493 | 1.42 | 0.00574 |
| 800 | 0.549 | 0.589 | 3430 | 0.489 | 2.00 | 0.00679 |
| 1450 | 0.497 | 0.521 | 3450 | 0.486 | 2.73 | 0.00767 |
| 2700 | 0.458 | 0.464 | 3420 | 0.490 | 3.58 | 0.00870 |
| 5000 | 0.428 | 0.439 | 3350 | 0.495 | 3.97 | 0.00932 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 57.1 | 0.641 | 0.0868 | 0.272 | 0.0859 | 0.220 | 0.201 |
| 1 | 75.9 | 0.452 | 0.0988 | 0.449 | 0.0438 | 0.355 | 0.334 |
| 2 | 87.1 | 0.612 | 0.115 | 0.273 | 0.0462 | 0.588 | 0.518 |
| 3 | 91.9 | 0.530 | 0.0854 | 0.384 | 0.0489 | 0.591 | 0.566 |
| 4 | 108 | 0.671 | 0.0923 | 0.236 | 0.0539 | 0.688 | 0.554 |
| 5 | 95.4 | 0.734 | 0.0867 | 0.179 | 0.0564 | 0.636 | 0.547 |
| 6 | 104 | 0.769 | 0.0819 | 0.149 | 0.0505 | 0.683 | 0.569 |
| 7 | 86.3 | 0.749 | 0.0838 | 0.167 | 0.0448 | 0.672 | 0.587 |
| 8 | 90.6 | 0.768 | 0.0758 | 0.156 | 0.0386 | 0.698 | 0.594 |
| 9 | 78.5 | 0.713 | 0.0687 | 0.219 | 0.0383 | 0.674 | 0.620 |
| 10 | 81.3 | 0.604 | 0.0542 | 0.342 | 0.0397 | 0.691 | 0.643 |
| 11 | 76.5 | 0.732 | 0.0615 | 0.207 | 0.0337 | 0.653 | 0.652 |
| 12 | 79.3 | 0.750 | 0.0676 | 0.183 | 0.0298 | 0.668 | 0.673 |
| 13 | 83.4 | 0.753 | 0.0645 | 0.182 | 0.0232 | 0.668 | 0.687 |
| 14 | 89.7 | 0.777 | 0.0581 | 0.165 | 0.0212 | 0.700 | 0.704 |
| 15 | 88.3 | 0.730 | 0.0558 | 0.215 | 0.0217 | 0.765 | 0.776 |
| 16 | 112 | 0.813 | 0.0308 | 0.156 | 0.0338 | 0.922 | 0.799 |
| 17 | 100 | 0.739 | 0.0226 | 0.239 | 0.0185 | 0.908 | 0.765 |
| 18 | 108 | 0.746 | 0.0192 | 0.235 | 0.0174 | 0.878 | 0.789 |
| 19 | 105 | 0.750 | 0.0129 | 0.237 | 0.0211 | 0.894 | 0.793 |
| 20 | 118 | 0.688 | 0.0100 | 0.302 | 0.0129 | 0.946 | 0.889 |
| 21 | 145 | 0.688 | 0.00733 | 0.304 | 0.00847 | 0.934 | 0.887 |
| 22 | 186 | 0.650 | 0.00585 | 0.344 | 0.00438 | 0.931 | 0.912 |
| 23 | 219 | 0.657 | 0.00497 | 0.338 | 0.00271 | 0.947 | 0.881 |
| 24 | 241 | 0.574 | 0.00368 | 0.422 | 0.00309 | 0.883 | 0.875 |
| 25 | 274 | 0.587 | 0.00283 | 0.410 | 0.00355 | 0.885 | 0.893 |
| 26 | 255 | 0.477 | 0.00199 | 0.521 | 0.00797 | 0.833 | 0.917 |
| 27 | 118 | 0.370 | 0.000645 | 0.630 | 0.0174 | 0.511 | 0.845 |

## h. Anomalies

- layers keeping over three times the uniform count (64.0): [23, 24, 25, 26]
- the mask needs a scale of 1.39 on its selection numbers to keep exactly K
