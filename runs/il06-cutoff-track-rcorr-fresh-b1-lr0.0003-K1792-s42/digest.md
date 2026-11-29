# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0003-K1792-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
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

- reached the count: yes (active_count 1787 against K 1792, -0.3%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.02% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.458 against train_kl_window_mean 0.459 over the last 10% of steps (-0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.459 | 0.430 [+6.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.442 | 0.422 [+4.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.444 | 0.422 [+5.1%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1787 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 100: spike: one training batch at 1.63 nats against a mean of 0.764 before it
- step 1100: spike: one training batch at 1.64 nats against a mean of 0.745 before it
- step 1850: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.55 nats against a mean of 0.573 before it
- step 4700: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.444 nats
- step 5000: kept set never stops changing (final rate 0.215 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000275)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | 0.673 | 0 | 0 |
| 10 | 1.96 | 1.86 | 2420 | 0.657 | 0.422 | 0.00768 |
| 20 | 1.02 | 1.19 | 2200 | 0.708 | 0.981 | 0.0161 |
| 40 | 0.790 | 0.851 | 1940 | 0.750 | 1.95 | 0.0226 |
| 60 | 0.751 | 0.765 | 1800 | 0.751 | 2.92 | 0.0263 |
| 120 | 0.892 | 0.926 | 1980 | 0.758 | 8.45 | 0.0451 |
| 220 | 0.820 | 0.784 | 1840 | 0.768 | 12.6 | 0.0526 |
| 420 | 0.749 | 0.744 | 1800 | 0.774 | 18.7 | 0.0667 |
| 800 | 0.727 | 0.778 | 1780 | 0.764 | 26.4 | 0.0812 |
| 1450 | 0.672 | 0.696 | 1750 | 0.765 | 34.9 | 0.0963 |
| 2700 | 0.582 | 0.591 | 1780 | 0.759 | 43.2 | 0.109 |
| 5000 | 0.444 | 0.459 | 1790 | 0.750 | 45.6 | 0.115 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 63.3 | 0.336 | 0.523 | 0.141 | 0.184 | 6.89 | 5.14 |
| 1 | 65.4 | 0.371 | 0.466 | 0.163 | 0.156 | 8.26 | 5.70 |
| 2 | 65.9 | 0.462 | 0.402 | 0.136 | 0.163 | 8.69 | 5.97 |
| 3 | 66.9 | 0.490 | 0.372 | 0.138 | 0.129 | 8.71 | 5.98 |
| 4 | 66.2 | 0.558 | 0.340 | 0.102 | 0.127 | 8.51 | 6.06 |
| 5 | 64.9 | 0.535 | 0.357 | 0.108 | 0.128 | 8.71 | 5.97 |
| 6 | 64.2 | 0.577 | 0.345 | 0.0772 | 0.103 | 9.11 | 6.06 |
| 7 | 62.9 | 0.579 | 0.325 | 0.0965 | 0.0790 | 9.06 | 6.06 |
| 8 | 63.3 | 0.577 | 0.321 | 0.102 | 0.0669 | 9.09 | 6.03 |
| 9 | 62.5 | 0.567 | 0.305 | 0.128 | 0.0821 | 8.54 | 6.09 |
| 10 | 62.0 | 0.529 | 0.289 | 0.182 | 0.0674 | 8.39 | 6.33 |
| 11 | 62.1 | 0.568 | 0.305 | 0.128 | 0.0593 | 8.63 | 6.53 |
| 12 | 61.3 | 0.562 | 0.299 | 0.139 | 0.0478 | 8.71 | 6.63 |
| 13 | 62.2 | 0.569 | 0.301 | 0.130 | 0.0474 | 8.85 | 6.84 |
| 14 | 63.8 | 0.587 | 0.282 | 0.131 | 0.0507 | 8.76 | 7.00 |
| 15 | 64.4 | 0.558 | 0.258 | 0.184 | 0.0640 | 8.66 | 7.28 |
| 16 | 63.3 | 0.623 | 0.213 | 0.164 | 0.0714 | 8.20 | 7.66 |
| 17 | 63.1 | 0.674 | 0.172 | 0.155 | 0.0578 | 8.65 | 7.99 |
| 18 | 63.5 | 0.672 | 0.163 | 0.165 | 0.0572 | 8.81 | 8.36 |
| 19 | 63.2 | 0.673 | 0.139 | 0.188 | 0.0673 | 8.57 | 8.82 |
| 20 | 63.5 | 0.658 | 0.119 | 0.223 | 0.0555 | 8.63 | 9.05 |
| 21 | 63.4 | 0.648 | 0.0880 | 0.264 | 0.0534 | 8.51 | 9.24 |
| 22 | 63.1 | 0.612 | 0.0815 | 0.306 | 0.0407 | 8.77 | 9.18 |
| 23 | 62.3 | 0.621 | 0.0786 | 0.301 | 0.0343 | 9.08 | 9.29 |
| 24 | 63.2 | 0.572 | 0.0669 | 0.361 | 0.0346 | 9.14 | 9.57 |
| 25 | 64.6 | 0.577 | 0.0729 | 0.350 | 0.0372 | 9.23 | 10.1 |
| 26 | 66.1 | 0.564 | 0.0668 | 0.369 | 0.0655 | 8.70 | 10.6 |
| 27 | 66.8 | 0.419 | 0.0363 | 0.545 | 0.240 | 7.00 | 10.4 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
