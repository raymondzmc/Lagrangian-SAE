# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s42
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

- reached the count: yes (active_count 3570 against K 3584, -0.4%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.08% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.297 against train_kl_window_mean 0.306 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.307 | 0.334 [-8.1%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.296 | 0.318 [-6.9%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.296 | 0.318 [-7.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3570 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 430: spike: one training batch at 1.28 nats against a mean of 0.493 before it
- step 700: spike: one training batch at 1.21 nats against a mean of 0.471 before it
- step 950: spike: one training batch at 1.26 nats against a mean of 0.464 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 4650: active_count within 1% of K from here on
- step 4850: best validation_kl on the probe batch: 0.293 nats
- step 5000: kept set never stops changing (final rate 0.200 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000103)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.90 | - | 3740 | 0.751 | 0 | 0 |
| 10 | 1.47 | 1.22 | 4160 | 0.732 | 0.164 | 0.00320 |
| 20 | 0.886 | 0.921 | 3910 | 0.753 | 0.393 | 0.00717 |
| 40 | 0.605 | 0.658 | 3700 | 0.776 | 0.814 | 0.0126 |
| 60 | 0.541 | 0.569 | 3580 | 0.776 | 1.21 | 0.0154 |
| 120 | 0.498 | 0.516 | 3630 | 0.778 | 2.77 | 0.0220 |
| 220 | 0.474 | 0.480 | 3590 | 0.781 | 4.58 | 0.0280 |
| 420 | 0.477 | 0.493 | 3610 | 0.786 | 7.10 | 0.0360 |
| 800 | 0.436 | 0.488 | 3560 | 0.788 | 10.4 | 0.0447 |
| 1450 | 0.426 | 0.451 | 3560 | 0.786 | 13.8 | 0.0533 |
| 2700 | 0.379 | 0.387 | 3540 | 0.781 | 16.7 | 0.0605 |
| 5000 | 0.296 | 0.307 | 3570 | 0.771 | 17.4 | 0.0628 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.487 | 0.320 | 0.193 | 0.0836 | 2.75 | 2.14 |
| 1 | 133 | 0.454 | 0.297 | 0.249 | 0.0680 | 3.18 | 2.51 |
| 2 | 131 | 0.485 | 0.290 | 0.226 | 0.0672 | 3.30 | 2.61 |
| 3 | 133 | 0.556 | 0.249 | 0.196 | 0.0588 | 3.31 | 2.70 |
| 4 | 132 | 0.610 | 0.251 | 0.139 | 0.0585 | 3.25 | 2.77 |
| 5 | 129 | 0.613 | 0.251 | 0.136 | 0.0583 | 3.25 | 2.73 |
| 6 | 127 | 0.663 | 0.240 | 0.0968 | 0.0496 | 3.41 | 2.81 |
| 7 | 126 | 0.652 | 0.227 | 0.121 | 0.0374 | 3.37 | 2.84 |
| 8 | 126 | 0.653 | 0.225 | 0.121 | 0.0323 | 3.44 | 2.84 |
| 9 | 124 | 0.643 | 0.208 | 0.149 | 0.0299 | 3.29 | 2.85 |
| 10 | 125 | 0.599 | 0.190 | 0.211 | 0.0325 | 3.22 | 2.91 |
| 11 | 123 | 0.656 | 0.193 | 0.150 | 0.0275 | 3.29 | 2.92 |
| 12 | 123 | 0.651 | 0.188 | 0.161 | 0.0262 | 3.32 | 2.94 |
| 13 | 125 | 0.660 | 0.188 | 0.152 | 0.0213 | 3.35 | 3.01 |
| 14 | 127 | 0.672 | 0.176 | 0.152 | 0.0238 | 3.36 | 3.07 |
| 15 | 128 | 0.637 | 0.162 | 0.200 | 0.0287 | 3.32 | 3.18 |
| 16 | 128 | 0.716 | 0.123 | 0.161 | 0.0345 | 3.26 | 3.33 |
| 17 | 127 | 0.713 | 0.105 | 0.182 | 0.0247 | 3.48 | 3.39 |
| 18 | 127 | 0.719 | 0.0975 | 0.184 | 0.0261 | 3.45 | 3.49 |
| 19 | 129 | 0.717 | 0.0768 | 0.206 | 0.0318 | 3.37 | 3.60 |
| 20 | 127 | 0.688 | 0.0635 | 0.249 | 0.0236 | 3.30 | 3.64 |
| 21 | 127 | 0.670 | 0.0459 | 0.284 | 0.0206 | 3.24 | 3.62 |
| 22 | 126 | 0.633 | 0.0402 | 0.327 | 0.0136 | 3.28 | 3.55 |
| 23 | 125 | 0.653 | 0.0376 | 0.309 | 0.0115 | 3.39 | 3.52 |
| 24 | 126 | 0.601 | 0.0304 | 0.369 | 0.0111 | 3.40 | 3.56 |
| 25 | 128 | 0.618 | 0.0326 | 0.350 | 0.0125 | 3.44 | 3.66 |
| 26 | 130 | 0.626 | 0.0292 | 0.345 | 0.0212 | 3.28 | 3.77 |
| 27 | 132 | 0.434 | 0.0126 | 0.554 | 0.0333 | 2.48 | 3.65 |

## h. Anomalies

- none flagged
