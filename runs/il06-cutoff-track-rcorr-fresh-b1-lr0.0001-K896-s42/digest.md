# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 32 a layer, seed 42.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 895.3 against K 896.0, -0.1%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.82% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.495 against train_kl_window_mean 0.514 over the last 10% of steps (-3.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.515 | 0.548 [-6.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.493 | 0.529 [-6.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.493 | 0.529 [-6.9%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 895.3 | 896.0 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.83 nats against a mean of 0.734 before it
- step 1250: spike: one training batch at 1.44 nats against a mean of 0.695 before it
- step 1600: spike: one training batch at 1.39 nats against a mean of 0.657 before it
- step 2350: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 4700: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.490 nats
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.42 | - | 1050 | 0.618 | 0 | 0 |
| 10 | 3.06 | 3.29 | 1220 | 0.618 | 0.157 | 0.00380 |
| 20 | 2.31 | 2.40 | 1150 | 0.651 | 0.414 | 0.00917 |
| 40 | 1.37 | 1.45 | 958 | 0.710 | 0.898 | 0.0186 |
| 60 | 1.15 | 1.17 | 897 | 0.707 | 1.28 | 0.0220 |
| 120 | 0.952 | 0.973 | 904 | 0.707 | 2.57 | 0.0288 |
| 220 | 0.849 | 0.860 | 906 | 0.712 | 4.25 | 0.0354 |
| 420 | 0.778 | 0.797 | 915 | 0.721 | 6.71 | 0.0440 |
| 800 | 0.695 | 0.734 | 887 | 0.716 | 9.73 | 0.0531 |
| 1450 | 0.663 | 0.676 | 898 | 0.719 | 13.4 | 0.0638 |
| 2700 | 0.583 | 0.599 | 884 | 0.715 | 17.1 | 0.0745 |
| 5000 | 0.493 | 0.520 | 895 | 0.708 | 18.6 | 0.0803 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 31.5 | 0.459 | 0.333 | 0.208 | 0.0875 | 2.38 | 1.87 |
| 1 | 33.2 | 0.420 | 0.303 | 0.277 | 0.127 | 2.67 | 2.09 |
| 2 | 33.3 | 0.436 | 0.317 | 0.246 | 0.0845 | 2.92 | 2.39 |
| 3 | 33.8 | 0.521 | 0.264 | 0.215 | 0.0749 | 3.22 | 2.54 |
| 4 | 33.1 | 0.587 | 0.261 | 0.152 | 0.0711 | 3.28 | 2.53 |
| 5 | 32.7 | 0.578 | 0.266 | 0.156 | 0.0664 | 3.27 | 2.46 |
| 6 | 32.0 | 0.631 | 0.258 | 0.111 | 0.0662 | 3.46 | 2.50 |
| 7 | 31.3 | 0.621 | 0.244 | 0.136 | 0.0481 | 3.41 | 2.54 |
| 8 | 31.2 | 0.619 | 0.243 | 0.138 | 0.0439 | 3.44 | 2.53 |
| 9 | 30.7 | 0.599 | 0.227 | 0.174 | 0.0433 | 3.21 | 2.58 |
| 10 | 30.9 | 0.533 | 0.215 | 0.252 | 0.0433 | 3.11 | 2.69 |
| 11 | 31.0 | 0.579 | 0.236 | 0.185 | 0.0372 | 3.13 | 2.75 |
| 12 | 30.8 | 0.574 | 0.233 | 0.193 | 0.0340 | 3.14 | 2.80 |
| 13 | 31.6 | 0.585 | 0.230 | 0.185 | 0.0285 | 3.20 | 2.89 |
| 14 | 32.4 | 0.593 | 0.222 | 0.185 | 0.0304 | 3.20 | 2.94 |
| 15 | 32.4 | 0.556 | 0.205 | 0.239 | 0.0372 | 3.20 | 3.13 |
| 16 | 32.2 | 0.628 | 0.164 | 0.208 | 0.0529 | 3.35 | 3.37 |
| 17 | 32.0 | 0.661 | 0.124 | 0.216 | 0.0391 | 3.83 | 3.50 |
| 18 | 32.0 | 0.642 | 0.125 | 0.233 | 0.0422 | 3.82 | 3.81 |
| 19 | 31.6 | 0.630 | 0.104 | 0.265 | 0.0544 | 3.80 | 4.12 |
| 20 | 32.1 | 0.596 | 0.0899 | 0.314 | 0.0461 | 3.99 | 4.36 |
| 21 | 31.7 | 0.581 | 0.0695 | 0.350 | 0.0423 | 4.05 | 4.60 |
| 22 | 31.4 | 0.543 | 0.0625 | 0.395 | 0.0325 | 4.16 | 4.71 |
| 23 | 30.9 | 0.565 | 0.0611 | 0.374 | 0.0267 | 4.34 | 4.77 |
| 24 | 31.3 | 0.513 | 0.0484 | 0.439 | 0.0266 | 4.32 | 4.91 |
| 25 | 32.0 | 0.515 | 0.0502 | 0.435 | 0.0303 | 4.34 | 5.15 |
| 26 | 32.9 | 0.515 | 0.0457 | 0.439 | 0.0482 | 4.18 | 5.39 |
| 27 | 33.5 | 0.386 | 0.0172 | 0.597 | 0.0770 | 2.91 | 5.25 |

## h. Anomalies

- none flagged
