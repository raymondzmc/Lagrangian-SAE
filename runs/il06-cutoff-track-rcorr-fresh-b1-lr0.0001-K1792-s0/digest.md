# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s0

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s0
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 64 a layer, seed 0.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 1784 against K 1792, -0.4%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.22% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.400 against train_kl_window_mean 0.411 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.409 | 0.434 [-5.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.397 | 0.424 [-6.3%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.399 | 0.424 [-5.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1784 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 1.54 nats against a mean of 0.564 before it
- step 1800: spike: one training batch at 1.34 nats against a mean of 0.533 before it
- step 2050: output_share_from_bypass at 90% of its final value
- step 2200: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.30 nats against a mean of 0.484 before it
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.397 nats
- step 5000: kept set never stops changing (final rate 0.219 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.08 | - | 1970 | 0.670 | 0 | 0 |
| 10 | 2.33 | 2.18 | 2270 | 0.668 | 0.165 | 0.00355 |
| 20 | 1.46 | 1.56 | 2110 | 0.700 | 0.417 | 0.00843 |
| 40 | 0.909 | 1.06 | 1890 | 0.740 | 0.868 | 0.0155 |
| 60 | 0.812 | 0.874 | 1810 | 0.740 | 1.26 | 0.0190 |
| 120 | 0.708 | 0.741 | 1810 | 0.741 | 2.58 | 0.0239 |
| 220 | 0.616 | 0.642 | 1820 | 0.744 | 4.22 | 0.0300 |
| 420 | 0.664 | 0.637 | 1820 | 0.752 | 6.93 | 0.0384 |
| 800 | 0.570 | 0.564 | 1760 | 0.750 | 9.90 | 0.0471 |
| 1450 | 0.536 | 0.546 | 1770 | 0.750 | 13.6 | 0.0563 |
| 2700 | 0.475 | 0.506 | 1800 | 0.752 | 17.4 | 0.0659 |
| 5000 | 0.399 | 0.401 | 1780 | 0.738 | 18.2 | 0.0697 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.8 | 0.483 | 0.312 | 0.204 | 0.0807 | 2.32 | 1.90 |
| 1 | 66.6 | 0.439 | 0.296 | 0.265 | 0.0731 | 3.03 | 2.46 |
| 2 | 66.2 | 0.469 | 0.313 | 0.218 | 0.0802 | 3.32 | 2.74 |
| 3 | 67.3 | 0.535 | 0.259 | 0.206 | 0.0705 | 3.39 | 2.84 |
| 4 | 65.8 | 0.599 | 0.254 | 0.147 | 0.0705 | 3.32 | 2.89 |
| 5 | 64.4 | 0.595 | 0.257 | 0.148 | 0.0614 | 3.29 | 2.84 |
| 6 | 63.3 | 0.648 | 0.247 | 0.105 | 0.0583 | 3.50 | 2.91 |
| 7 | 62.0 | 0.639 | 0.232 | 0.129 | 0.0428 | 3.45 | 2.93 |
| 8 | 61.9 | 0.638 | 0.233 | 0.129 | 0.0389 | 3.49 | 2.90 |
| 9 | 61.0 | 0.621 | 0.215 | 0.164 | 0.0374 | 3.38 | 2.93 |
| 10 | 61.5 | 0.567 | 0.200 | 0.233 | 0.0383 | 3.30 | 3.01 |
| 11 | 61.8 | 0.623 | 0.208 | 0.169 | 0.0336 | 3.34 | 3.04 |
| 12 | 61.0 | 0.618 | 0.205 | 0.177 | 0.0303 | 3.33 | 3.06 |
| 13 | 61.8 | 0.626 | 0.205 | 0.168 | 0.0260 | 3.39 | 3.12 |
| 14 | 62.8 | 0.637 | 0.193 | 0.171 | 0.0276 | 3.40 | 3.17 |
| 15 | 63.3 | 0.603 | 0.177 | 0.220 | 0.0315 | 3.37 | 3.30 |
| 16 | 63.6 | 0.682 | 0.138 | 0.179 | 0.0443 | 3.36 | 3.47 |
| 17 | 62.8 | 0.689 | 0.112 | 0.199 | 0.0316 | 3.70 | 3.55 |
| 18 | 62.9 | 0.684 | 0.110 | 0.206 | 0.0348 | 3.68 | 3.73 |
| 19 | 63.2 | 0.677 | 0.0887 | 0.234 | 0.0436 | 3.62 | 3.91 |
| 20 | 63.9 | 0.646 | 0.0763 | 0.277 | 0.0355 | 3.67 | 4.04 |
| 21 | 63.2 | 0.632 | 0.0562 | 0.312 | 0.0306 | 3.66 | 4.14 |
| 22 | 63.0 | 0.594 | 0.0498 | 0.356 | 0.0232 | 3.73 | 4.13 |
| 23 | 62.2 | 0.616 | 0.0474 | 0.336 | 0.0200 | 3.83 | 4.14 |
| 24 | 63.8 | 0.562 | 0.0391 | 0.399 | 0.0185 | 3.84 | 4.23 |
| 25 | 64.8 | 0.577 | 0.0409 | 0.383 | 0.0209 | 3.89 | 4.37 |
| 26 | 68.1 | 0.581 | 0.0359 | 0.383 | 0.0319 | 3.71 | 4.54 |
| 27 | 67.4 | 0.433 | 0.0152 | 0.552 | 0.0504 | 2.74 | 4.40 |

## h. Anomalies

- none flagged
