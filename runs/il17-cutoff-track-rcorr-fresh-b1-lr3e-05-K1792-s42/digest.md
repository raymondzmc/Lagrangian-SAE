# Digest: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr3e-05-K1792-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr3e-05-K1792-s42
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

- reached the count: no (active_count 1767 against K 1792, -1.4%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.24% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.494 against train_kl_window_mean 0.527 over the last 10% of steps (-6.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.523 | 0.548 [-4.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.487 | 0.510 [-4.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.492 | 0.510 [-3.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1767 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2200: output_share_from_bypass at 90% of its final value
- step 2600: re-mixing matrix at 90% of its final change
- step 2800: bypass matrix at 90% of its final norm
- step 3550: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.484 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.284 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 4.15 | 4.73 | 1690 | 0.714 | 0.0815 | 0.000548 |
| 20 | 3.22 | 3.48 | 1930 | 0.692 | 0.220 | 0.00146 |
| 40 | 2.20 | 2.26 | 1780 | 0.697 | 0.554 | 0.00351 |
| 60 | 1.40 | 1.65 | 1720 | 0.698 | 0.829 | 0.00514 |
| 120 | 0.940 | 0.987 | 1710 | 0.711 | 1.46 | 0.00709 |
| 220 | 0.792 | 0.900 | 1750 | 0.710 | 2.19 | 0.00821 |
| 420 | 0.719 | 0.784 | 1760 | 0.714 | 3.33 | 0.00969 |
| 800 | 0.655 | 0.682 | 1740 | 0.712 | 4.91 | 0.0112 |
| 1450 | 0.598 | 0.630 | 1750 | 0.714 | 6.92 | 0.0127 |
| 2700 | 0.527 | 0.566 | 1750 | 0.712 | 9.13 | 0.0145 |
| 5000 | 0.492 | 0.526 | 1770 | 0.707 | 9.97 | 0.0155 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 60.1 | 0.620 | 0.120 | 0.260 | 0.0649 | 0.507 | 0.466 |
| 1 | 66.7 | 0.462 | 0.131 | 0.407 | 0.0423 | 0.958 | 0.902 |
| 2 | 65.0 | 0.597 | 0.151 | 0.252 | 0.0519 | 1.48 | 1.26 |
| 3 | 68.2 | 0.526 | 0.115 | 0.360 | 0.0541 | 1.57 | 1.35 |
| 4 | 68.2 | 0.657 | 0.126 | 0.217 | 0.0572 | 1.72 | 1.30 |
| 5 | 65.7 | 0.715 | 0.119 | 0.165 | 0.0591 | 1.59 | 1.28 |
| 6 | 63.5 | 0.748 | 0.113 | 0.140 | 0.0583 | 1.65 | 1.29 |
| 7 | 62.4 | 0.732 | 0.112 | 0.156 | 0.0459 | 1.65 | 1.31 |
| 8 | 62.7 | 0.753 | 0.102 | 0.145 | 0.0438 | 1.69 | 1.33 |
| 9 | 60.9 | 0.706 | 0.0893 | 0.205 | 0.0433 | 1.61 | 1.38 |
| 10 | 60.8 | 0.600 | 0.0720 | 0.328 | 0.0433 | 1.61 | 1.43 |
| 11 | 58.8 | 0.718 | 0.0826 | 0.200 | 0.0374 | 1.59 | 1.47 |
| 12 | 58.3 | 0.737 | 0.0859 | 0.178 | 0.0339 | 1.61 | 1.47 |
| 13 | 60.0 | 0.739 | 0.0831 | 0.178 | 0.0268 | 1.66 | 1.52 |
| 14 | 62.0 | 0.760 | 0.0756 | 0.165 | 0.0255 | 1.72 | 1.55 |
| 15 | 61.4 | 0.707 | 0.0764 | 0.217 | 0.0259 | 1.73 | 1.78 |
| 16 | 63.9 | 0.783 | 0.0480 | 0.169 | 0.0502 | 2.04 | 1.98 |
| 17 | 60.3 | 0.721 | 0.0349 | 0.244 | 0.0257 | 2.22 | 1.97 |
| 18 | 60.9 | 0.722 | 0.0312 | 0.247 | 0.0254 | 2.17 | 2.07 |
| 19 | 62.6 | 0.728 | 0.0224 | 0.250 | 0.0291 | 2.24 | 2.15 |
| 20 | 61.0 | 0.661 | 0.0179 | 0.321 | 0.0211 | 2.39 | 2.47 |
| 21 | 63.2 | 0.661 | 0.0142 | 0.325 | 0.0171 | 2.42 | 2.52 |
| 22 | 62.5 | 0.619 | 0.0120 | 0.369 | 0.0130 | 2.47 | 2.62 |
| 23 | 62.8 | 0.627 | 0.0110 | 0.362 | 0.0106 | 2.54 | 2.60 |
| 24 | 62.6 | 0.539 | 0.00800 | 0.453 | 0.0129 | 2.38 | 2.62 |
| 25 | 65.6 | 0.545 | 0.00645 | 0.449 | 0.0166 | 2.36 | 2.68 |
| 26 | 67.3 | 0.420 | 0.00454 | 0.575 | 0.0260 | 2.17 | 2.68 |
| 27 | 69.8 | 0.367 | 0.00142 | 0.631 | 0.0481 | 1.38 | 2.45 |

## h. Anomalies

- none flagged
