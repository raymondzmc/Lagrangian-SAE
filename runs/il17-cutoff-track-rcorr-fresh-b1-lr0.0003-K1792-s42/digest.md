# Digest: il17-cutoff-track-rcorr-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il17-cutoff-track-rcorr-fresh-b1-lr0.0003-K1792-s42
- parent: il17-cutoff-rcorr-fresh-b1-lr0.0003-K1792-s42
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

- reached the count: no (active_count 1764 against K 1792, -1.6%)
- NaN or spike: yes (0 non-finite values, 19 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.53% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.607 against train_kl_window_mean 0.651 over the last 10% of steps (-6.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.638 | 0.548 [+16.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.592 | 0.510 [+16.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.597 | 0.510 [+17.1%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1764 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1400: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.90 nats against a mean of 0.937 before it
- step 2250: re-mixing matrix at 90% of its final change
- step 2350: bypass matrix at 90% of its final norm
- step 3500: spike: one training batch at 2.17 nats against a mean of 0.742 before it
- step 4200: spike: one training batch at 2.26 nats against a mean of 0.694 before it
- step 4950: best validation_kl on the probe batch: 0.591 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.300 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000325)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.66 | - | 1570 | 0.710 | 0 | 0 |
| 10 | 2.42 | 3.72 | 2440 | 0.639 | 0.685 | 0.00318 |
| 20 | 1.54 | 1.87 | 2160 | 0.689 | 1.57 | 0.00694 |
| 40 | 0.995 | 1.13 | 1910 | 0.736 | 3.02 | 0.00962 |
| 60 | 0.896 | 1.08 | 1750 | 0.732 | 4.38 | 0.0108 |
| 120 | 0.830 | 0.881 | 1760 | 0.736 | 9.99 | 0.0135 |
| 220 | 0.825 | 0.923 | 1780 | 0.740 | 17.7 | 0.0176 |
| 420 | 0.956 | 1.04 | 1740 | 0.745 | 29.5 | 0.0246 |
| 800 | 0.959 | 0.983 | 1750 | 0.750 | 43.2 | 0.0323 |
| 1450 | 0.919 | 1.01 | 1810 | 0.748 | 58.3 | 0.0397 |
| 2700 | 0.831 | 0.833 | 1740 | 0.737 | 72.9 | 0.0438 |
| 5000 | 0.597 | 0.638 | 1760 | 0.728 | 77.0 | 0.0440 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 60.1 | 0.500 | 0.302 | 0.198 | 0.0842 | 4.27 | 3.82 |
| 1 | 67.5 | 0.423 | 0.349 | 0.227 | 0.0958 | 9.29 | 7.40 |
| 2 | 67.5 | 0.473 | 0.387 | 0.140 | 0.135 | 13.0 | 9.11 |
| 3 | 69.0 | 0.482 | 0.324 | 0.194 | 0.115 | 13.8 | 9.45 |
| 4 | 67.4 | 0.586 | 0.300 | 0.114 | 0.107 | 14.1 | 9.14 |
| 5 | 64.9 | 0.620 | 0.284 | 0.0966 | 0.0977 | 13.3 | 9.02 |
| 6 | 64.3 | 0.649 | 0.261 | 0.0901 | 0.0925 | 14.1 | 9.02 |
| 7 | 62.4 | 0.631 | 0.264 | 0.105 | 0.0717 | 14.0 | 9.22 |
| 8 | 61.1 | 0.650 | 0.247 | 0.104 | 0.0633 | 14.2 | 9.15 |
| 9 | 60.2 | 0.634 | 0.218 | 0.148 | 0.0716 | 13.1 | 9.46 |
| 10 | 61.1 | 0.596 | 0.183 | 0.221 | 0.0654 | 13.4 | 9.93 |
| 11 | 57.8 | 0.661 | 0.204 | 0.135 | 0.0576 | 14.1 | 10.5 |
| 12 | 56.5 | 0.669 | 0.203 | 0.128 | 0.0473 | 14.0 | 10.7 |
| 13 | 57.7 | 0.674 | 0.198 | 0.128 | 0.0438 | 14.2 | 11.0 |
| 14 | 60.0 | 0.695 | 0.179 | 0.126 | 0.0437 | 14.3 | 11.3 |
| 15 | 60.7 | 0.678 | 0.158 | 0.164 | 0.0466 | 13.9 | 12.1 |
| 16 | 64.0 | 0.740 | 0.106 | 0.154 | 0.0757 | 14.7 | 12.7 |
| 17 | 59.5 | 0.740 | 0.0860 | 0.174 | 0.0475 | 14.9 | 12.9 |
| 18 | 60.6 | 0.749 | 0.0752 | 0.176 | 0.0488 | 14.7 | 13.4 |
| 19 | 62.8 | 0.763 | 0.0544 | 0.183 | 0.0613 | 15.0 | 13.9 |
| 20 | 62.4 | 0.706 | 0.0481 | 0.246 | 0.0576 | 16.6 | 16.6 |
| 21 | 63.5 | 0.692 | 0.0396 | 0.268 | 0.0494 | 17.1 | 17.1 |
| 22 | 63.9 | 0.650 | 0.0364 | 0.313 | 0.0477 | 17.8 | 18.1 |
| 23 | 62.2 | 0.616 | 0.0360 | 0.348 | 0.0361 | 18.1 | 18.3 |
| 24 | 63.6 | 0.528 | 0.0272 | 0.445 | 0.0416 | 17.4 | 18.7 |
| 25 | 67.1 | 0.522 | 0.0254 | 0.452 | 0.0469 | 17.7 | 19.1 |
| 26 | 67.5 | 0.370 | 0.0203 | 0.610 | 0.167 | 16.6 | 19.3 |
| 27 | 68.7 | 0.398 | 0.0115 | 0.591 | 0.439 | 12.7 | 19.1 |

## h. Anomalies

- layer 27 alone costs 0.439 nats, 6.94 times the median layer
