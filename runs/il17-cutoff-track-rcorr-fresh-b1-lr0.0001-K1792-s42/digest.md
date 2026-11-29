# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s42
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

- reached the count: no (active_count 1768 against K 1792, -1.3%)
- NaN or spike: yes (0 non-finite values, 24 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.65% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.475 against train_kl_window_mean 0.527 over the last 10% of steps (-9.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.521 | 0.548 [-5.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.470 | 0.510 [-7.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.470 | 0.510 [-7.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1768 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1550: output_share_from_bypass at 90% of its final value
- step 1550: spike: one training batch at 2.13 nats against a mean of 0.656 before it
- step 1700: spike: one training batch at 2.80 nats against a mean of 0.705 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2400: bypass matrix at 90% of its final norm
- step 3150: spike: one training batch at 1.90 nats against a mean of 0.575 before it
- step 4950: best validation_kl on the probe batch: 0.468 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.279 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000123)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 3.67 | 4.32 | 1870 | 0.705 | 0.253 | 0.00149 |
| 20 | 2.61 | 2.79 | 2100 | 0.675 | 0.618 | 0.00326 |
| 40 | 1.27 | 1.54 | 1820 | 0.701 | 1.26 | 0.00649 |
| 60 | 1.04 | 1.22 | 1750 | 0.715 | 1.76 | 0.00774 |
| 120 | 0.808 | 0.867 | 1730 | 0.716 | 3.50 | 0.00936 |
| 220 | 0.720 | 0.832 | 1760 | 0.722 | 5.95 | 0.0111 |
| 420 | 0.686 | 0.739 | 1710 | 0.723 | 9.52 | 0.0132 |
| 800 | 0.654 | 0.718 | 1780 | 0.734 | 14.7 | 0.0165 |
| 1450 | 0.617 | 0.660 | 1760 | 0.735 | 20.5 | 0.0192 |
| 2700 | 0.593 | 0.632 | 1780 | 0.736 | 27.2 | 0.0229 |
| 5000 | 0.470 | 0.523 | 1770 | 0.721 | 28.7 | 0.0240 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 60.1 | 0.584 | 0.176 | 0.239 | 0.0551 | 1.31 | 1.26 |
| 1 | 67.3 | 0.474 | 0.186 | 0.340 | 0.0452 | 2.80 | 2.33 |
| 2 | 65.5 | 0.548 | 0.252 | 0.199 | 0.0649 | 4.79 | 3.73 |
| 3 | 66.9 | 0.515 | 0.200 | 0.285 | 0.0671 | 5.17 | 3.98 |
| 4 | 66.8 | 0.636 | 0.198 | 0.166 | 0.0624 | 5.44 | 3.83 |
| 5 | 65.8 | 0.684 | 0.186 | 0.130 | 0.0626 | 4.95 | 3.74 |
| 6 | 64.9 | 0.715 | 0.173 | 0.112 | 0.0639 | 5.22 | 3.75 |
| 7 | 62.7 | 0.704 | 0.169 | 0.127 | 0.0474 | 5.16 | 3.80 |
| 8 | 63.6 | 0.726 | 0.153 | 0.121 | 0.0487 | 5.39 | 3.79 |
| 9 | 61.3 | 0.693 | 0.136 | 0.171 | 0.0473 | 5.13 | 3.90 |
| 10 | 61.1 | 0.617 | 0.107 | 0.276 | 0.0490 | 5.03 | 4.07 |
| 11 | 58.1 | 0.708 | 0.124 | 0.168 | 0.0445 | 5.05 | 4.24 |
| 12 | 58.6 | 0.726 | 0.125 | 0.149 | 0.0370 | 5.08 | 4.31 |
| 13 | 59.3 | 0.730 | 0.121 | 0.148 | 0.0330 | 5.15 | 4.44 |
| 14 | 62.5 | 0.750 | 0.109 | 0.141 | 0.0314 | 5.19 | 4.51 |
| 15 | 62.0 | 0.716 | 0.100 | 0.184 | 0.0326 | 5.13 | 4.82 |
| 16 | 63.5 | 0.782 | 0.0636 | 0.155 | 0.0587 | 5.50 | 5.03 |
| 17 | 60.1 | 0.744 | 0.0488 | 0.207 | 0.0319 | 5.69 | 5.02 |
| 18 | 61.3 | 0.749 | 0.0425 | 0.208 | 0.0325 | 5.61 | 5.23 |
| 19 | 63.0 | 0.758 | 0.0310 | 0.211 | 0.0376 | 5.74 | 5.39 |
| 20 | 61.3 | 0.695 | 0.0264 | 0.278 | 0.0287 | 6.33 | 6.33 |
| 21 | 62.7 | 0.698 | 0.0212 | 0.281 | 0.0236 | 6.45 | 6.46 |
| 22 | 62.7 | 0.658 | 0.0188 | 0.323 | 0.0195 | 6.67 | 6.84 |
| 23 | 62.2 | 0.655 | 0.0180 | 0.327 | 0.0154 | 6.86 | 6.84 |
| 24 | 62.9 | 0.567 | 0.0134 | 0.420 | 0.0188 | 6.58 | 6.92 |
| 25 | 65.5 | 0.564 | 0.0120 | 0.424 | 0.0240 | 6.67 | 7.09 |
| 26 | 66.9 | 0.422 | 0.00964 | 0.568 | 0.0425 | 6.19 | 7.15 |
| 27 | 69.8 | 0.434 | 0.00384 | 0.562 | 0.0849 | 4.27 | 6.72 |

## h. Anomalies

- none flagged
