# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s1

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s1
- parent: il06-cutoff-rcorr-fresh-b1-lr0.0001-K3584-s1
- git commit: 8fe897cb64
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: each layer's cut-off moves 5% of the way to the batch's own cut-off at every training step, so the count stays at K on average while the correction trains; nothing about the selection is trained
- config diff from the parent:
  - trainable.mask.track_cut: (absent) -> 0.05

## b. Hypothesis and predictions

**Hypothesis**

Amendment 2's variable-count baseline, kept calibrated. As first built the untrained cut-off drifted while the correction trained: at the end it kept 1.1 to 1.5 times K on Qwen3-0.6B and 1.3 to 1.8 times K on Qwen3-1.7B (the scale that scoring needed to bring it back to K), so it was scored far from the count it trained at. Here the cut-off follows the activations. 128 a layer, seed 1.

**Predictions**

- the scale for exactly K at scoring is within 3% of 1
- below the drifting version at exactly K (its handicap removed), and below top-k with the correction
- above the kept form: per-neuron thresholds add something beyond a count that varies by token
- under-trained

## c. Health flags

- reached the count: yes (active_count 3583 against K 3584, -0.0%)
- NaN or spike: yes (0 non-finite values, 9 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.89% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.305 against train_kl_window_mean 0.309 over the last 10% of steps (-1.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.309 | 0.330 [-6.5%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.302 | 0.320 [-5.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.302 | 0.320 [-5.6%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3583 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1250: spike: one training batch at 1.35 nats against a mean of 0.441 before it
- step 1300: spike: one training batch at 1.52 nats against a mean of 0.448 before it
- step 1800: active_count within 1% of K from here on
- step 1900: output_share_from_bypass at 90% of its final value
- step 1900: spike: one training batch at 1.92 nats against a mean of 0.429 before it
- step 2000: re-mixing matrix at 90% of its final change
- step 2100: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: best validation_kl on the probe batch: 0.300 nats
- step 5000: kept set never stops changing (final rate 0.204 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.93 | - | 3700 | 0.749 | 0 | 0 |
| 10 | 0.992 | 1.28 | 3980 | 0.751 | 0.147 | 0.00295 |
| 20 | 0.799 | 0.908 | 3830 | 0.763 | 0.361 | 0.00662 |
| 40 | 0.610 | 0.645 | 3730 | 0.774 | 0.754 | 0.0120 |
| 60 | 0.568 | 0.580 | 3610 | 0.775 | 1.12 | 0.0147 |
| 120 | 0.513 | 0.522 | 3570 | 0.777 | 2.66 | 0.0214 |
| 220 | 0.475 | 0.493 | 3580 | 0.780 | 4.34 | 0.0265 |
| 420 | 0.468 | 0.489 | 3530 | 0.782 | 7.28 | 0.0347 |
| 800 | 0.456 | 0.463 | 3550 | 0.786 | 9.88 | 0.0432 |
| 1450 | 0.429 | 0.464 | 3550 | 0.788 | 13.1 | 0.0513 |
| 2700 | 0.380 | 0.359 | 3580 | 0.781 | 16.4 | 0.0594 |
| 5000 | 0.302 | 0.313 | 3580 | 0.772 | 17.0 | 0.0615 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.487 | 0.323 | 0.191 | 0.0810 | 2.54 | 2.10 |
| 1 | 132 | 0.456 | 0.288 | 0.256 | 0.0679 | 2.98 | 2.33 |
| 2 | 131 | 0.483 | 0.278 | 0.240 | 0.0717 | 3.16 | 2.51 |
| 3 | 134 | 0.557 | 0.246 | 0.197 | 0.0594 | 3.19 | 2.64 |
| 4 | 133 | 0.612 | 0.247 | 0.141 | 0.0572 | 3.18 | 2.68 |
| 5 | 130 | 0.617 | 0.247 | 0.136 | 0.0582 | 3.15 | 2.64 |
| 6 | 128 | 0.666 | 0.236 | 0.0983 | 0.0496 | 3.29 | 2.72 |
| 7 | 126 | 0.656 | 0.223 | 0.121 | 0.0371 | 3.29 | 2.74 |
| 8 | 126 | 0.660 | 0.219 | 0.121 | 0.0313 | 3.33 | 2.73 |
| 9 | 125 | 0.650 | 0.200 | 0.150 | 0.0294 | 3.16 | 2.76 |
| 10 | 125 | 0.600 | 0.185 | 0.215 | 0.0328 | 3.11 | 2.81 |
| 11 | 125 | 0.665 | 0.187 | 0.148 | 0.0276 | 3.16 | 2.83 |
| 12 | 124 | 0.654 | 0.182 | 0.164 | 0.0257 | 3.20 | 2.86 |
| 13 | 127 | 0.665 | 0.181 | 0.153 | 0.0216 | 3.24 | 2.92 |
| 14 | 128 | 0.675 | 0.171 | 0.154 | 0.0233 | 3.18 | 2.96 |
| 15 | 127 | 0.636 | 0.159 | 0.205 | 0.0280 | 3.18 | 3.07 |
| 16 | 128 | 0.719 | 0.121 | 0.160 | 0.0331 | 3.08 | 3.23 |
| 17 | 126 | 0.716 | 0.103 | 0.181 | 0.0238 | 3.45 | 3.24 |
| 18 | 126 | 0.718 | 0.0976 | 0.184 | 0.0246 | 3.38 | 3.39 |
| 19 | 128 | 0.718 | 0.0754 | 0.207 | 0.0309 | 3.46 | 3.51 |
| 20 | 127 | 0.685 | 0.0628 | 0.252 | 0.0235 | 3.36 | 3.59 |
| 21 | 126 | 0.667 | 0.0462 | 0.287 | 0.0199 | 3.34 | 3.60 |
| 22 | 126 | 0.629 | 0.0398 | 0.331 | 0.0141 | 3.37 | 3.55 |
| 23 | 125 | 0.655 | 0.0374 | 0.307 | 0.0111 | 3.45 | 3.52 |
| 24 | 127 | 0.599 | 0.0301 | 0.371 | 0.0109 | 3.44 | 3.54 |
| 25 | 128 | 0.619 | 0.0324 | 0.349 | 0.0123 | 3.46 | 3.65 |
| 26 | 131 | 0.626 | 0.0285 | 0.346 | 0.0205 | 3.27 | 3.74 |
| 27 | 132 | 0.430 | 0.0123 | 0.558 | 0.0314 | 2.48 | 3.62 |

## h. Anomalies

- none flagged
