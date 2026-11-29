# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0003-K3584-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0003-K3584-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0003-K3584-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 128 a layer, seed 42.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 3567 against K 3584, -0.5%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.57% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.391 against train_kl_window_mean 0.384 over the last 10% of steps (+1.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.386 | 0.334 [+15.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.385 | 0.318 [+20.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.382 | 0.318 [+20.1%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3567 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 750: spike: one training batch at 1.52 nats against a mean of 0.685 before it
- step 1100: spike: one training batch at 1.56 nats against a mean of 0.645 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 2100: bypass matrix at 90% of its final norm
- step 2150: re-mixing matrix at 90% of its final change
- step 3100: spike: one training batch at 1.12 nats against a mean of 0.489 before it
- step 4650: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.382 nats
- step 5000: kept set never stops changing (final rate 0.198 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000262)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.03 | 1.10 | 4260 | 0.729 | 0.393 | 0.00648 |
| 20 | 0.650 | 0.779 | 4000 | 0.769 | 0.902 | 0.0133 |
| 40 | 0.562 | 0.607 | 3760 | 0.783 | 1.90 | 0.0193 |
| 60 | 0.539 | 0.555 | 3640 | 0.784 | 2.98 | 0.0227 |
| 120 | 0.823 | 0.811 | 3840 | 0.799 | 8.79 | 0.0431 |
| 220 | 0.853 | 0.818 | 3690 | 0.798 | 14.1 | 0.0537 |
| 420 | 0.749 | 0.746 | 3590 | 0.805 | 21.9 | 0.0713 |
| 800 | 0.640 | 0.685 | 3580 | 0.803 | 27.8 | 0.0815 |
| 1450 | 0.601 | 0.607 | 3560 | 0.796 | 35.8 | 0.0940 |
| 2700 | 0.550 | 0.532 | 3570 | 0.794 | 43.4 | 0.105 |
| 5000 | 0.382 | 0.383 | 3570 | 0.781 | 45.1 | 0.108 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.323 | 0.540 | 0.137 | 0.236 | 8.15 | 6.11 |
| 1 | 132 | 0.367 | 0.479 | 0.154 | 0.251 | 8.26 | 6.00 |
| 2 | 131 | 0.458 | 0.405 | 0.137 | 0.163 | 8.49 | 6.05 |
| 3 | 132 | 0.499 | 0.368 | 0.133 | 0.127 | 8.67 | 6.19 |
| 4 | 131 | 0.564 | 0.335 | 0.101 | 0.130 | 8.53 | 6.36 |
| 5 | 129 | 0.547 | 0.348 | 0.105 | 0.109 | 8.73 | 6.33 |
| 6 | 128 | 0.585 | 0.341 | 0.0741 | 0.101 | 9.11 | 6.45 |
| 7 | 126 | 0.587 | 0.317 | 0.0955 | 0.0756 | 9.08 | 6.50 |
| 8 | 127 | 0.582 | 0.322 | 0.0963 | 0.0726 | 9.11 | 6.52 |
| 9 | 125 | 0.577 | 0.304 | 0.119 | 0.0652 | 8.69 | 6.56 |
| 10 | 125 | 0.545 | 0.283 | 0.172 | 0.0653 | 8.51 | 6.75 |
| 11 | 124 | 0.592 | 0.289 | 0.119 | 0.0573 | 8.63 | 6.87 |
| 12 | 124 | 0.588 | 0.282 | 0.130 | 0.0490 | 8.70 | 6.95 |
| 13 | 125 | 0.596 | 0.282 | 0.122 | 0.0434 | 8.76 | 7.08 |
| 14 | 127 | 0.607 | 0.266 | 0.127 | 0.0485 | 8.68 | 7.23 |
| 15 | 128 | 0.584 | 0.245 | 0.171 | 0.0598 | 8.61 | 7.53 |
| 16 | 128 | 0.656 | 0.195 | 0.149 | 0.0600 | 8.27 | 7.86 |
| 17 | 126 | 0.689 | 0.160 | 0.151 | 0.0490 | 8.58 | 7.99 |
| 18 | 127 | 0.694 | 0.148 | 0.158 | 0.0476 | 8.60 | 8.24 |
| 19 | 128 | 0.701 | 0.122 | 0.177 | 0.0529 | 8.36 | 8.62 |
| 20 | 126 | 0.685 | 0.103 | 0.213 | 0.0413 | 8.30 | 8.70 |
| 21 | 127 | 0.671 | 0.0752 | 0.254 | 0.0382 | 8.10 | 8.72 |
| 22 | 126 | 0.634 | 0.0700 | 0.296 | 0.0287 | 8.33 | 8.59 |
| 23 | 124 | 0.640 | 0.0688 | 0.292 | 0.0246 | 8.61 | 8.63 |
| 24 | 125 | 0.588 | 0.0581 | 0.354 | 0.0247 | 8.62 | 8.84 |
| 25 | 128 | 0.608 | 0.0640 | 0.328 | 0.0257 | 8.75 | 9.24 |
| 26 | 130 | 0.592 | 0.0623 | 0.345 | 0.0558 | 8.21 | 9.62 |
| 27 | 131 | 0.413 | 0.0343 | 0.553 | 0.283 | 6.89 | 9.34 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
