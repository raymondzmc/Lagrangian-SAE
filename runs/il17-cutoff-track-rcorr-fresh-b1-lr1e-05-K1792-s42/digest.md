# Digest: il17-cutoff-track-rcorr-fresh-b1-lr1e-05-K1792-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr1e-05-K1792-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr1e-05-K1792-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 64 a layer, seed 42.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: no (active_count 1746 against K 1792, -2.6%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.54% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.579 against train_kl_window_mean 0.599 over the last 10% of steps (-3.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.598 | 0.548 [+9.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.568 | 0.510 [+11.4%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.580 | 0.510 [+13.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1746 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1600: spike: one training batch at 1.43 nats against a mean of 0.686 before it
- step 2200: output_share_from_bypass at 90% of its final value
- step 2250: correction_update_to_weight_ratio under 1e-4 from here on
- step 2800: re-mixing matrix at 90% of its final change
- step 3000: bypass matrix at 90% of its final norm
- step 4750: best validation_kl on the probe batch: 0.569 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.280 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 4.42 | 4.90 | 1630 | 0.711 | 0.0265 | 0.000179 |
| 20 | 4.12 | 4.12 | 1650 | 0.709 | 0.0795 | 0.000562 |
| 40 | 3.38 | 3.19 | 1830 | 0.689 | 0.230 | 0.00166 |
| 60 | 2.69 | 2.64 | 1730 | 0.696 | 0.395 | 0.00278 |
| 120 | 1.33 | 1.53 | 1690 | 0.700 | 0.758 | 0.00521 |
| 220 | 1.00 | 1.20 | 1720 | 0.703 | 1.08 | 0.00654 |
| 420 | 0.846 | 0.924 | 1730 | 0.705 | 1.51 | 0.00764 |
| 800 | 0.741 | 0.784 | 1720 | 0.708 | 2.11 | 0.00892 |
| 1450 | 0.652 | 0.705 | 1740 | 0.709 | 2.89 | 0.0101 |
| 2700 | 0.628 | 0.632 | 1720 | 0.706 | 3.83 | 0.0115 |
| 5000 | 0.580 | 0.595 | 1750 | 0.706 | 4.30 | 0.0122 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 60.1 | 0.638 | 0.0923 | 0.269 | 0.0797 | 0.262 | 0.242 |
| 1 | 65.7 | 0.459 | 0.0938 | 0.447 | 0.0465 | 0.375 | 0.323 |
| 2 | 63.9 | 0.616 | 0.111 | 0.273 | 0.0540 | 0.513 | 0.441 |
| 3 | 66.2 | 0.528 | 0.0911 | 0.381 | 0.0514 | 0.513 | 0.510 |
| 4 | 66.3 | 0.671 | 0.0970 | 0.232 | 0.0618 | 0.624 | 0.510 |
| 5 | 65.1 | 0.733 | 0.0893 | 0.177 | 0.0617 | 0.581 | 0.514 |
| 6 | 63.6 | 0.761 | 0.0893 | 0.149 | 0.0579 | 0.660 | 0.568 |
| 7 | 61.5 | 0.743 | 0.0914 | 0.166 | 0.0466 | 0.668 | 0.603 |
| 8 | 62.1 | 0.759 | 0.0840 | 0.157 | 0.0437 | 0.710 | 0.617 |
| 9 | 59.5 | 0.704 | 0.0773 | 0.219 | 0.0424 | 0.698 | 0.655 |
| 10 | 59.8 | 0.593 | 0.0620 | 0.345 | 0.0441 | 0.721 | 0.685 |
| 11 | 58.3 | 0.721 | 0.0701 | 0.208 | 0.0363 | 0.673 | 0.701 |
| 12 | 57.5 | 0.735 | 0.0781 | 0.187 | 0.0335 | 0.683 | 0.728 |
| 13 | 59.4 | 0.736 | 0.0759 | 0.188 | 0.0253 | 0.699 | 0.751 |
| 14 | 61.4 | 0.759 | 0.0689 | 0.172 | 0.0242 | 0.741 | 0.776 |
| 15 | 60.9 | 0.708 | 0.0664 | 0.225 | 0.0245 | 0.797 | 0.870 |
| 16 | 63.3 | 0.791 | 0.0385 | 0.170 | 0.0505 | 0.985 | 0.912 |
| 17 | 61.0 | 0.722 | 0.0281 | 0.250 | 0.0244 | 1.04 | 0.897 |
| 18 | 61.5 | 0.721 | 0.0255 | 0.253 | 0.0238 | 0.998 | 0.948 |
| 19 | 62.1 | 0.724 | 0.0175 | 0.259 | 0.0280 | 1.02 | 0.965 |
| 20 | 60.2 | 0.652 | 0.0136 | 0.334 | 0.0197 | 1.09 | 1.10 |
| 21 | 63.0 | 0.650 | 0.0104 | 0.339 | 0.0158 | 1.08 | 1.12 |
| 22 | 61.7 | 0.606 | 0.00872 | 0.385 | 0.0115 | 1.08 | 1.17 |
| 23 | 62.0 | 0.609 | 0.00763 | 0.383 | 0.00962 | 1.12 | 1.15 |
| 24 | 61.4 | 0.518 | 0.00541 | 0.476 | 0.0112 | 1.02 | 1.15 |
| 25 | 63.5 | 0.523 | 0.00421 | 0.473 | 0.0153 | 0.992 | 1.17 |
| 26 | 65.6 | 0.405 | 0.00279 | 0.592 | 0.0231 | 0.919 | 1.19 |
| 27 | 69.0 | 0.320 | 0.000972 | 0.679 | 0.0389 | 0.602 | 1.10 |

## h. Anomalies

- none flagged
