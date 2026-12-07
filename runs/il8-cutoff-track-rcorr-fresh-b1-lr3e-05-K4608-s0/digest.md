# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K4608-s0

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K4608-s0
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4622 against K 4608, +0.3%)
- NaN or spike: yes (0 non-finite values, 22 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +2.32% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.540 against train_kl_window_mean 0.568 over the last 10% of steps (-5.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.571 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.540 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.545 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4622 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 900: output_share_from_bypass at 90% of its final value
- step 900: spike: one training batch at 2.97 nats against a mean of 0.737 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2150: bypass matrix at 90% of its final norm
- step 2450: spike: one training batch at 3.07 nats against a mean of 0.727 before it
- step 3650: spike: one training batch at 2.92 nats against a mean of 0.655 before it
- step 4050: correction_update_to_weight_ratio under 1e-4 from here on
- step 4550: best validation_kl on the probe batch: 0.531 nats
- step 5000: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.304 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.69 | - | 4660 | 0.534 | 0 | 0 |
| 10 | 3.72 | 4.78 | 6760 | 0.580 | 0.183 | 0.00377 |
| 20 | 1.24 | 2.13 | 5840 | 0.649 | 0.522 | 0.00843 |
| 40 | 0.844 | 0.976 | 5010 | 0.712 | 1.08 | 0.0125 |
| 60 | 0.783 | 0.836 | 4460 | 0.717 | 1.58 | 0.0152 |
| 120 | 0.690 | 0.792 | 4380 | 0.703 | 3.64 | 0.0214 |
| 220 | 0.681 | 0.807 | 4490 | 0.708 | 6.35 | 0.0260 |
| 420 | 0.628 | 0.728 | 4760 | 0.712 | 9.96 | 0.0307 |
| 800 | 0.675 | 0.749 | 4390 | 0.705 | 14.9 | 0.0378 |
| 1450 | 0.717 | 0.803 | 4460 | 0.705 | 20.4 | 0.0473 |
| 2700 | 0.647 | 0.661 | 4620 | 0.687 | 25.4 | 0.0513 |
| 5000 | 0.545 | 0.572 | 4620 | 0.675 | 26.5 | 0.0506 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 115 | 0.327 | 0.408 | 0.265 | 0.127 | 3.96 | 4.05 |
| 1 | 150 | 0.325 | 0.457 | 0.218 | 0.0663 | 4.37 | 3.27 |
| 2 | 146 | 0.444 | 0.401 | 0.155 | 0.0510 | 4.36 | 3.46 |
| 3 | 151 | 0.526 | 0.321 | 0.153 | 0.0380 | 4.49 | 3.50 |
| 4 | 154 | 0.441 | 0.241 | 0.319 | 0.0329 | 4.48 | 3.61 |
| 5 | 147 | 0.515 | 0.199 | 0.286 | 0.0284 | 4.49 | 3.67 |
| 6 | 136 | 0.569 | 0.194 | 0.237 | 0.0429 | 4.26 | 3.72 |
| 7 | 137 | 0.629 | 0.218 | 0.153 | 0.0266 | 4.22 | 3.77 |
| 8 | 130 | 0.667 | 0.204 | 0.129 | 0.0319 | 4.19 | 3.77 |
| 9 | 132 | 0.654 | 0.203 | 0.143 | 0.0295 | 4.04 | 3.74 |
| 10 | 129 | 0.639 | 0.202 | 0.159 | 0.0348 | 4.20 | 3.70 |
| 11 | 126 | 0.626 | 0.209 | 0.164 | 0.0319 | 4.17 | 3.69 |
| 12 | 124 | 0.631 | 0.196 | 0.173 | 0.0325 | 4.24 | 3.69 |
| 13 | 122 | 0.647 | 0.210 | 0.143 | 0.0313 | 4.24 | 3.68 |
| 14 | 125 | 0.650 | 0.213 | 0.137 | 0.0309 | 4.30 | 3.69 |
| 15 | 124 | 0.672 | 0.216 | 0.112 | 0.0301 | 4.31 | 3.72 |
| 16 | 127 | 0.617 | 0.196 | 0.187 | 0.0266 | 4.23 | 3.73 |
| 17 | 126 | 0.650 | 0.212 | 0.138 | 0.0270 | 4.30 | 3.80 |
| 18 | 127 | 0.691 | 0.206 | 0.103 | 0.0262 | 4.24 | 3.84 |
| 19 | 127 | 0.657 | 0.168 | 0.175 | 0.0251 | 4.31 | 3.88 |
| 20 | 124 | 0.712 | 0.169 | 0.119 | 0.0224 | 4.51 | 3.91 |
| 21 | 127 | 0.762 | 0.159 | 0.0790 | 0.0256 | 4.54 | 3.95 |
| 22 | 125 | 0.751 | 0.124 | 0.125 | 0.0330 | 4.57 | 4.07 |
| 23 | 122 | 0.731 | 0.0955 | 0.174 | 0.0304 | 4.64 | 4.15 |
| 24 | 121 | 0.699 | 0.0741 | 0.227 | 0.0241 | 4.60 | 4.19 |
| 25 | 122 | 0.754 | 0.0691 | 0.177 | 0.0224 | 4.69 | 4.24 |
| 26 | 122 | 0.734 | 0.0613 | 0.205 | 0.0191 | 4.71 | 4.30 |
| 27 | 123 | 0.746 | 0.0554 | 0.199 | 0.0205 | 4.75 | 4.34 |
| 28 | 124 | 0.732 | 0.0443 | 0.224 | 0.0225 | 4.74 | 4.39 |
| 29 | 120 | 0.693 | 0.0371 | 0.270 | 0.0175 | 4.75 | 4.43 |
| 30 | 117 | 0.652 | 0.0312 | 0.317 | 0.0178 | 4.78 | 4.48 |
| 31 | 115 | 0.655 | 0.0279 | 0.317 | 0.0269 | 4.77 | 4.52 |
| 32 | 117 | 0.695 | 0.0281 | 0.277 | 0.0261 | 4.84 | 4.59 |
| 33 | 118 | 0.629 | 0.0232 | 0.348 | 0.0217 | 4.71 | 4.63 |
| 34 | 129 | 0.379 | 0.0138 | 0.607 | 0.0464 | 4.49 | 4.57 |
| 35 | 143 | 0.643 | 0.00553 | 0.352 | 0.0619 | 3.37 | 4.40 |

## h. Anomalies

- the probe took 2710 of 25200 seconds, over the 10% allowed
