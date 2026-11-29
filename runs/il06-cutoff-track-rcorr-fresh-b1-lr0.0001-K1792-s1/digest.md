# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s1

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K1792-s1
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K1792-s1
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 64 a layer, seed 1.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 1791 against K 1792, -0.1%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.14% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.400 against train_kl_window_mean 0.405 over the last 10% of steps (-1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.403 | 0.436 [-7.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.400 | 0.428 [-6.7%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.400 | 0.428 [-6.7%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1791 | 1792 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1650: spike: one training batch at 1.31 nats against a mean of 0.535 before it
- step 1950: spike: one training batch at 1.29 nats against a mean of 0.516 before it
- step 2300: output_share_from_bypass at 90% of its final value
- step 2350: re-mixing matrix at 90% of its final change
- step 2500: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.60 nats against a mean of 0.476 before it
- step 4200: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.395 nats
- step 5000: kept set never stops changing (final rate 0.224 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.11 | - | 1930 | 0.669 | 0 | 0 |
| 10 | 2.20 | 2.27 | 2240 | 0.666 | 0.153 | 0.00328 |
| 20 | 1.73 | 1.62 | 2140 | 0.690 | 0.387 | 0.00774 |
| 40 | 1.36 | 0.989 | 1990 | 0.717 | 0.804 | 0.0142 |
| 60 | 1.28 | 0.854 | 1920 | 0.718 | 1.13 | 0.0171 |
| 120 | 0.927 | 0.729 | 1820 | 0.733 | 2.39 | 0.0234 |
| 220 | 0.667 | 0.676 | 1760 | 0.741 | 3.98 | 0.0294 |
| 420 | 0.599 | 0.647 | 1760 | 0.747 | 6.35 | 0.0365 |
| 800 | 0.539 | 0.560 | 1790 | 0.746 | 9.11 | 0.0445 |
| 1450 | 0.533 | 0.572 | 1790 | 0.755 | 12.6 | 0.0547 |
| 2700 | 0.453 | 0.455 | 1790 | 0.750 | 16.2 | 0.0644 |
| 5000 | 0.400 | 0.408 | 1790 | 0.739 | 17.3 | 0.0687 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.8 | 0.495 | 0.297 | 0.209 | 0.0841 | 2.09 | 1.69 |
| 1 | 66.8 | 0.446 | 0.278 | 0.276 | 0.0676 | 2.62 | 2.11 |
| 2 | 66.9 | 0.462 | 0.283 | 0.255 | 0.0717 | 2.93 | 2.30 |
| 3 | 67.1 | 0.541 | 0.248 | 0.211 | 0.0697 | 2.97 | 2.44 |
| 4 | 66.3 | 0.600 | 0.249 | 0.151 | 0.0642 | 3.12 | 2.45 |
| 5 | 64.8 | 0.603 | 0.249 | 0.148 | 0.0606 | 3.03 | 2.42 |
| 6 | 64.0 | 0.655 | 0.240 | 0.106 | 0.0578 | 3.26 | 2.48 |
| 7 | 63.2 | 0.650 | 0.223 | 0.127 | 0.0413 | 3.19 | 2.52 |
| 8 | 63.1 | 0.647 | 0.224 | 0.128 | 0.0364 | 3.29 | 2.52 |
| 9 | 62.1 | 0.630 | 0.206 | 0.164 | 0.0351 | 3.10 | 2.56 |
| 10 | 62.1 | 0.574 | 0.194 | 0.232 | 0.0379 | 3.04 | 2.64 |
| 11 | 62.8 | 0.629 | 0.205 | 0.165 | 0.0328 | 3.05 | 2.69 |
| 12 | 62.0 | 0.622 | 0.201 | 0.177 | 0.0293 | 3.07 | 2.73 |
| 13 | 63.4 | 0.632 | 0.200 | 0.168 | 0.0254 | 3.15 | 2.82 |
| 14 | 64.1 | 0.640 | 0.190 | 0.169 | 0.0264 | 3.15 | 2.88 |
| 15 | 64.1 | 0.603 | 0.178 | 0.219 | 0.0310 | 3.15 | 3.06 |
| 16 | 64.1 | 0.682 | 0.139 | 0.179 | 0.0439 | 3.22 | 3.25 |
| 17 | 63.6 | 0.692 | 0.112 | 0.195 | 0.0310 | 3.61 | 3.36 |
| 18 | 63.6 | 0.688 | 0.109 | 0.203 | 0.0334 | 3.61 | 3.56 |
| 19 | 63.5 | 0.678 | 0.0884 | 0.233 | 0.0441 | 3.51 | 3.75 |
| 20 | 63.5 | 0.645 | 0.0754 | 0.280 | 0.0355 | 3.61 | 3.89 |
| 21 | 63.1 | 0.630 | 0.0558 | 0.314 | 0.0311 | 3.59 | 4.01 |
| 22 | 62.5 | 0.592 | 0.0495 | 0.358 | 0.0236 | 3.67 | 4.02 |
| 23 | 61.8 | 0.619 | 0.0474 | 0.333 | 0.0193 | 3.81 | 4.04 |
| 24 | 62.8 | 0.563 | 0.0382 | 0.399 | 0.0183 | 3.80 | 4.12 |
| 25 | 63.6 | 0.577 | 0.0403 | 0.383 | 0.0206 | 3.86 | 4.28 |
| 26 | 65.2 | 0.580 | 0.0358 | 0.384 | 0.0324 | 3.70 | 4.48 |
| 27 | 66.0 | 0.428 | 0.0150 | 0.557 | 0.0517 | 2.69 | 4.35 |

## h. Anomalies

- none flagged
