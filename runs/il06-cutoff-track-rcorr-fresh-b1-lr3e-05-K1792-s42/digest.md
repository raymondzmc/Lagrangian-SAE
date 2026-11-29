# Digest: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K1792-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr3e-05-K1792-s42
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

- reached the count: yes (active_count 1785 against K 1792, -0.4%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.31% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.419 against train_kl_window_mean 0.429 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.429 | 0.430 [-0.4%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.412 | 0.422 [-2.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.412 | 0.422 [-2.4%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1785 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2250: output_share_from_bypass at 90% of its final value
- step 2650: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.411 nats
- step 4950: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.221 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 2010 | 0.673 | 0 | 0 |
| 10 | 2.62 | 2.32 | 2120 | 0.678 | 0.0569 | 0.00137 |
| 20 | 2.39 | 1.83 | 2230 | 0.672 | 0.174 | 0.00388 |
| 40 | 1.51 | 1.32 | 1920 | 0.709 | 0.402 | 0.00894 |
| 60 | 0.958 | 1.02 | 1800 | 0.733 | 0.606 | 0.0128 |
| 120 | 0.777 | 0.805 | 1790 | 0.732 | 1.11 | 0.0179 |
| 220 | 0.686 | 0.696 | 1780 | 0.734 | 1.71 | 0.0218 |
| 420 | 0.618 | 0.615 | 1780 | 0.734 | 2.55 | 0.0256 |
| 800 | 0.548 | 0.574 | 1780 | 0.734 | 3.71 | 0.0309 |
| 1450 | 0.498 | 0.520 | 1770 | 0.730 | 5.10 | 0.0366 |
| 2700 | 0.450 | 0.470 | 1770 | 0.728 | 6.56 | 0.0426 |
| 5000 | 0.412 | 0.433 | 1780 | 0.723 | 7.22 | 0.0456 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 63.3 | 0.589 | 0.159 | 0.252 | 0.0649 | 0.638 | 0.583 |
| 1 | 65.9 | 0.468 | 0.181 | 0.351 | 0.0546 | 0.958 | 0.908 |
| 2 | 66.3 | 0.491 | 0.195 | 0.314 | 0.0607 | 1.11 | 1.07 |
| 3 | 67.0 | 0.560 | 0.159 | 0.281 | 0.0567 | 1.17 | 1.09 |
| 4 | 66.6 | 0.630 | 0.168 | 0.202 | 0.0529 | 1.24 | 1.10 |
| 5 | 64.6 | 0.641 | 0.172 | 0.187 | 0.0511 | 1.20 | 1.09 |
| 6 | 63.8 | 0.700 | 0.166 | 0.134 | 0.0508 | 1.27 | 1.12 |
| 7 | 62.8 | 0.683 | 0.156 | 0.161 | 0.0371 | 1.24 | 1.15 |
| 8 | 62.0 | 0.679 | 0.159 | 0.162 | 0.0309 | 1.28 | 1.15 |
| 9 | 61.3 | 0.650 | 0.147 | 0.202 | 0.0292 | 1.22 | 1.17 |
| 10 | 61.4 | 0.580 | 0.138 | 0.282 | 0.0294 | 1.19 | 1.23 |
| 11 | 61.3 | 0.648 | 0.145 | 0.207 | 0.0263 | 1.21 | 1.24 |
| 12 | 61.1 | 0.637 | 0.145 | 0.217 | 0.0245 | 1.22 | 1.26 |
| 13 | 62.8 | 0.646 | 0.146 | 0.209 | 0.0199 | 1.25 | 1.31 |
| 14 | 63.8 | 0.648 | 0.144 | 0.207 | 0.0207 | 1.28 | 1.34 |
| 15 | 64.5 | 0.607 | 0.134 | 0.258 | 0.0234 | 1.35 | 1.42 |
| 16 | 64.1 | 0.695 | 0.101 | 0.204 | 0.0355 | 1.39 | 1.52 |
| 17 | 63.7 | 0.680 | 0.0821 | 0.238 | 0.0238 | 1.62 | 1.56 |
| 18 | 63.5 | 0.673 | 0.0829 | 0.244 | 0.0266 | 1.60 | 1.71 |
| 19 | 63.7 | 0.662 | 0.0626 | 0.275 | 0.0345 | 1.58 | 1.79 |
| 20 | 63.7 | 0.620 | 0.0519 | 0.328 | 0.0273 | 1.62 | 1.87 |
| 21 | 63.2 | 0.593 | 0.0378 | 0.369 | 0.0232 | 1.63 | 1.93 |
| 22 | 63.1 | 0.556 | 0.0330 | 0.411 | 0.0166 | 1.64 | 1.94 |
| 23 | 62.3 | 0.584 | 0.0313 | 0.385 | 0.0139 | 1.67 | 1.93 |
| 24 | 63.2 | 0.528 | 0.0246 | 0.447 | 0.0128 | 1.62 | 1.95 |
| 25 | 64.2 | 0.544 | 0.0242 | 0.432 | 0.0153 | 1.62 | 1.98 |
| 26 | 65.4 | 0.554 | 0.0211 | 0.424 | 0.0244 | 1.60 | 2.04 |
| 27 | 66.1 | 0.363 | 0.00744 | 0.629 | 0.0333 | 1.14 | 1.96 |

## h. Anomalies

- none flagged
