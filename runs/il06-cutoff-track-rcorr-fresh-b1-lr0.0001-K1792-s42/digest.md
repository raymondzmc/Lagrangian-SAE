# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il06-joint-cut-frozen-fresh-b1-K1792-s42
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

- reached the count: yes (active_count 1782 against K 1792, -0.6%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.384 against train_kl_window_mean 0.398 over the last 10% of steps (-3.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.398 | 0.430 [-7.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.380 | 0.422 [-10.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.381 | 0.422 [-9.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1782 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: spike: one training batch at 1.19 nats against a mean of 0.582 before it
- step 2100: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.34 nats against a mean of 0.443 before it
- step 4700: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.378 nats
- step 5000: kept set never stops changing (final rate 0.211 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | 0.673 | 0 | 0 |
| 10 | 2.34 | 2.09 | 2330 | 0.660 | 0.172 | 0.00364 |
| 20 | 1.70 | 1.49 | 2100 | 0.699 | 0.424 | 0.00868 |
| 40 | 0.939 | 0.979 | 1920 | 0.735 | 0.881 | 0.0155 |
| 60 | 0.799 | 0.825 | 1800 | 0.740 | 1.26 | 0.0187 |
| 120 | 0.680 | 0.714 | 1790 | 0.738 | 2.65 | 0.0247 |
| 220 | 0.645 | 0.642 | 1800 | 0.744 | 4.36 | 0.0309 |
| 420 | 0.613 | 0.612 | 1790 | 0.753 | 6.88 | 0.0390 |
| 800 | 0.570 | 0.629 | 1780 | 0.754 | 10.0 | 0.0484 |
| 1450 | 0.516 | 0.540 | 1800 | 0.752 | 13.4 | 0.0568 |
| 2700 | 0.454 | 0.476 | 1780 | 0.748 | 16.8 | 0.0662 |
| 5000 | 0.381 | 0.401 | 1780 | 0.736 | 17.8 | 0.0702 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 63.3 | 0.497 | 0.293 | 0.210 | 0.0775 | 2.15 | 1.67 |
| 1 | 66.4 | 0.439 | 0.291 | 0.269 | 0.0769 | 2.82 | 2.26 |
| 2 | 66.4 | 0.458 | 0.303 | 0.239 | 0.0724 | 3.17 | 2.54 |
| 3 | 67.2 | 0.538 | 0.254 | 0.208 | 0.0665 | 3.23 | 2.60 |
| 4 | 66.4 | 0.601 | 0.252 | 0.148 | 0.0644 | 3.22 | 2.63 |
| 5 | 64.9 | 0.597 | 0.255 | 0.147 | 0.0606 | 3.21 | 2.58 |
| 6 | 63.5 | 0.652 | 0.244 | 0.104 | 0.0582 | 3.37 | 2.64 |
| 7 | 62.4 | 0.642 | 0.230 | 0.128 | 0.0423 | 3.34 | 2.67 |
| 8 | 62.0 | 0.639 | 0.230 | 0.130 | 0.0373 | 3.39 | 2.66 |
| 9 | 61.1 | 0.625 | 0.212 | 0.163 | 0.0362 | 3.21 | 2.70 |
| 10 | 61.5 | 0.568 | 0.199 | 0.233 | 0.0372 | 3.15 | 2.80 |
| 11 | 61.5 | 0.623 | 0.209 | 0.167 | 0.0334 | 3.24 | 2.85 |
| 12 | 61.0 | 0.619 | 0.204 | 0.177 | 0.0294 | 3.27 | 2.88 |
| 13 | 62.6 | 0.627 | 0.204 | 0.169 | 0.0248 | 3.33 | 2.98 |
| 14 | 63.8 | 0.638 | 0.194 | 0.169 | 0.0268 | 3.34 | 3.05 |
| 15 | 64.1 | 0.601 | 0.180 | 0.220 | 0.0317 | 3.34 | 3.19 |
| 16 | 63.5 | 0.678 | 0.139 | 0.183 | 0.0433 | 3.30 | 3.39 |
| 17 | 63.0 | 0.688 | 0.114 | 0.199 | 0.0310 | 3.65 | 3.48 |
| 18 | 63.5 | 0.684 | 0.110 | 0.206 | 0.0342 | 3.61 | 3.68 |
| 19 | 63.7 | 0.677 | 0.0897 | 0.234 | 0.0437 | 3.59 | 3.89 |
| 20 | 63.7 | 0.645 | 0.0767 | 0.279 | 0.0355 | 3.64 | 4.02 |
| 21 | 63.1 | 0.629 | 0.0566 | 0.314 | 0.0304 | 3.61 | 4.13 |
| 22 | 62.9 | 0.593 | 0.0506 | 0.356 | 0.0225 | 3.68 | 4.13 |
| 23 | 61.8 | 0.617 | 0.0479 | 0.335 | 0.0189 | 3.81 | 4.13 |
| 24 | 62.8 | 0.565 | 0.0389 | 0.396 | 0.0182 | 3.82 | 4.22 |
| 25 | 63.9 | 0.573 | 0.0408 | 0.386 | 0.0208 | 3.86 | 4.38 |
| 26 | 65.7 | 0.579 | 0.0369 | 0.384 | 0.0327 | 3.72 | 4.57 |
| 27 | 66.2 | 0.422 | 0.0157 | 0.563 | 0.0530 | 2.71 | 4.43 |

## h. Anomalies

- none flagged
