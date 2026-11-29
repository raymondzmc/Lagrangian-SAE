# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 256 a layer, seed 42.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 7123 against K 7168, -0.6%)
- NaN or spike: yes (0 non-finite values, 18 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.32% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.228 against train_kl_window_mean 0.237 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.239 | 0.261 [-8.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.229 | 0.247 [-7.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.226 | 0.247 [-8.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7123 | 7168 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 800: spike: one training batch at 1.26 nats against a mean of 0.397 before it
- step 850: spike: one training batch at 1.38 nats against a mean of 0.419 before it
- step 1700: output_share_from_bypass at 90% of its final value
- step 1900: re-mixing matrix at 90% of its final change
- step 1900: bypass matrix at 90% of its final norm
- step 3300: spike: one training batch at 1.01 nats against a mean of 0.303 before it
- step 4500: active_count within 1% of K from here on
- step 4700: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.223 nats
- step 5000: kept set never stops changing (final rate 0.168 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.749 | - | 7130 | 0.799 | 0 | 0 |
| 10 | 0.541 | 0.663 | 7560 | 0.798 | 0.148 | 0.00277 |
| 20 | 0.464 | 0.547 | 7340 | 0.802 | 0.343 | 0.00564 |
| 40 | 0.389 | 0.414 | 7290 | 0.808 | 0.753 | 0.00991 |
| 60 | 0.361 | 0.369 | 7160 | 0.809 | 1.19 | 0.0125 |
| 120 | 0.347 | 0.371 | 7280 | 0.813 | 2.90 | 0.0196 |
| 220 | 0.370 | 0.365 | 7190 | 0.814 | 4.88 | 0.0258 |
| 420 | 0.539 | 0.530 | 7380 | 0.832 | 8.55 | 0.0395 |
| 800 | 0.358 | 0.419 | 7160 | 0.826 | 11.3 | 0.0443 |
| 1450 | 0.332 | 0.359 | 7130 | 0.820 | 13.9 | 0.0504 |
| 2700 | 0.295 | 0.300 | 7110 | 0.817 | 16.3 | 0.0557 |
| 5000 | 0.226 | 0.237 | 7120 | 0.811 | 16.9 | 0.0575 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 253 | 0.492 | 0.324 | 0.184 | 0.0760 | 3.02 | 2.40 |
| 1 | 263 | 0.476 | 0.289 | 0.235 | 0.0683 | 3.24 | 2.59 |
| 2 | 260 | 0.512 | 0.275 | 0.213 | 0.0656 | 3.34 | 2.68 |
| 3 | 264 | 0.572 | 0.242 | 0.185 | 0.0557 | 3.32 | 2.76 |
| 4 | 262 | 0.623 | 0.243 | 0.133 | 0.0580 | 3.25 | 2.82 |
| 5 | 257 | 0.629 | 0.243 | 0.128 | 0.0502 | 3.26 | 2.80 |
| 6 | 254 | 0.674 | 0.233 | 0.0934 | 0.0429 | 3.40 | 2.87 |
| 7 | 251 | 0.666 | 0.218 | 0.116 | 0.0325 | 3.38 | 2.90 |
| 8 | 250 | 0.666 | 0.217 | 0.117 | 0.0275 | 3.42 | 2.91 |
| 9 | 247 | 0.656 | 0.201 | 0.144 | 0.0247 | 3.26 | 2.95 |
| 10 | 249 | 0.620 | 0.182 | 0.198 | 0.0273 | 3.25 | 2.97 |
| 11 | 249 | 0.683 | 0.177 | 0.139 | 0.0208 | 3.27 | 2.97 |
| 12 | 248 | 0.676 | 0.173 | 0.151 | 0.0205 | 3.28 | 2.98 |
| 13 | 251 | 0.684 | 0.175 | 0.141 | 0.0166 | 3.31 | 3.01 |
| 14 | 253 | 0.696 | 0.161 | 0.143 | 0.0191 | 3.27 | 3.06 |
| 15 | 255 | 0.664 | 0.146 | 0.191 | 0.0222 | 3.22 | 3.12 |
| 16 | 256 | 0.743 | 0.107 | 0.149 | 0.0249 | 3.08 | 3.17 |
| 17 | 253 | 0.730 | 0.0970 | 0.173 | 0.0174 | 3.22 | 3.23 |
| 18 | 253 | 0.740 | 0.0877 | 0.172 | 0.0166 | 3.24 | 3.29 |
| 19 | 256 | 0.741 | 0.0674 | 0.191 | 0.0191 | 3.13 | 3.38 |
| 20 | 254 | 0.711 | 0.0554 | 0.234 | 0.0138 | 3.05 | 3.39 |
| 21 | 253 | 0.690 | 0.0383 | 0.272 | 0.0115 | 2.98 | 3.33 |
| 22 | 254 | 0.648 | 0.0342 | 0.317 | 0.00819 | 3.03 | 3.26 |
| 23 | 251 | 0.667 | 0.0319 | 0.301 | 0.00662 | 3.14 | 3.22 |
| 24 | 252 | 0.614 | 0.0253 | 0.361 | 0.00613 | 3.14 | 3.24 |
| 25 | 256 | 0.639 | 0.0268 | 0.334 | 0.00654 | 3.15 | 3.31 |
| 26 | 258 | 0.643 | 0.0260 | 0.331 | 0.0132 | 2.98 | 3.38 |
| 27 | 261 | 0.417 | 0.0113 | 0.572 | 0.0302 | 2.37 | 3.25 |

## h. Anomalies

- none flagged
