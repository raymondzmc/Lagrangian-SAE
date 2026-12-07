# Digest: il8-topk-rcorr-fresh-b1-lr3e-05-K4608-s42

## a. Header

- run: il8-topk-rcorr-fresh-b1-lr3e-05-K4608-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 4608 against K 4608, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.05% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.551 against train_kl_window_mean 0.629 over the last 10% of steps (-12.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.614 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.542 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.542 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4608 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 650: spike: one training batch at 6.67 nats against a mean of 0.808 before it
- step 1200: output_share_from_bypass at 90% of its final value
- step 2000: spike: one training batch at 2.86 nats against a mean of 0.859 before it
- step 2200: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 4200: spike: one training batch at 2.57 nats against a mean of 0.647 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.537 nats
- step 5000: kept set never stops changing (final rate 0.307 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.49 | - | 4610 | 1.00 | 0 | 0 |
| 10 | 4.23 | 4.55 | 4610 | 1.00 | 0.199 | 0.00418 |
| 20 | 1.53 | 2.74 | 4610 | 1.00 | 0.533 | 0.00873 |
| 40 | 0.920 | 1.13 | 4610 | 1.00 | 1.11 | 0.0125 |
| 60 | 0.818 | 0.946 | 4610 | 1.00 | 1.63 | 0.0155 |
| 120 | 0.928 | 0.982 | 4610 | 1.00 | 4.06 | 0.0225 |
| 220 | 0.812 | 1.02 | 4610 | 1.00 | 7.02 | 0.0294 |
| 420 | 0.764 | 0.873 | 4610 | 1.00 | 10.2 | 0.0331 |
| 800 | 4.85 | 4.84 | 4610 | 1.00 | 14.6 | 0.0235 |
| 1450 | 1.01 | 1.20 | 4610 | 1.00 | 18.4 | 0.0508 |
| 2700 | 0.696 | 0.757 | 4610 | 1.00 | 24.2 | 0.0506 |
| 5000 | 0.542 | 0.621 | 4610 | 1.00 | 25.4 | 0.0493 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.342 | 0.391 | 0.267 | 0.147 | 3.16 | 3.07 |
| 1 | 128 | 0.321 | 0.471 | 0.208 | 9.15 | 3.55 | 2.64 |
| 2 | 128 | 0.373 | 0.486 | 0.142 | 0.133 | 3.65 | 2.74 |
| 3 | 128 | 0.512 | 0.330 | 0.158 | 0.0182 | 3.90 | 3.01 |
| 4 | 128 | 0.425 | 0.247 | 0.328 | 0.0265 | 3.88 | 3.25 |
| 5 | 128 | 0.496 | 0.206 | 0.298 | 0.0301 | 4.04 | 3.45 |
| 6 | 128 | 0.628 | 0.159 | 0.213 | 0.0401 | 4.11 | 3.57 |
| 7 | 128 | 0.618 | 0.222 | 0.160 | 0.0267 | 4.18 | 3.64 |
| 8 | 128 | 0.668 | 0.197 | 0.134 | 0.0330 | 4.12 | 3.61 |
| 9 | 128 | 0.651 | 0.199 | 0.150 | 0.0281 | 4.02 | 3.58 |
| 10 | 128 | 0.638 | 0.198 | 0.164 | 0.0347 | 4.08 | 3.55 |
| 11 | 128 | 0.626 | 0.203 | 0.170 | 0.0300 | 4.06 | 3.53 |
| 12 | 128 | 0.635 | 0.189 | 0.176 | 0.0294 | 4.08 | 3.53 |
| 13 | 128 | 0.652 | 0.202 | 0.146 | 0.0308 | 4.11 | 3.52 |
| 14 | 128 | 0.649 | 0.209 | 0.143 | 0.0303 | 4.14 | 3.52 |
| 15 | 128 | 0.673 | 0.210 | 0.117 | 0.0257 | 4.16 | 3.53 |
| 16 | 128 | 0.620 | 0.189 | 0.191 | 0.0229 | 4.06 | 3.56 |
| 17 | 128 | 0.650 | 0.208 | 0.142 | 0.0194 | 4.14 | 3.63 |
| 18 | 128 | 0.690 | 0.204 | 0.105 | 0.0219 | 4.09 | 3.68 |
| 19 | 128 | 0.658 | 0.166 | 0.175 | 0.0191 | 4.19 | 3.74 |
| 20 | 128 | 0.711 | 0.169 | 0.120 | 0.0160 | 4.40 | 3.77 |
| 21 | 128 | 0.762 | 0.158 | 0.0802 | 0.0207 | 4.43 | 3.81 |
| 22 | 128 | 0.755 | 0.122 | 0.124 | 0.0218 | 4.54 | 3.91 |
| 23 | 128 | 0.731 | 0.0936 | 0.175 | 0.0239 | 4.56 | 3.98 |
| 24 | 128 | 0.701 | 0.0741 | 0.224 | 0.0162 | 4.56 | 4.04 |
| 25 | 128 | 0.755 | 0.0686 | 0.176 | 0.0159 | 4.67 | 4.09 |
| 26 | 128 | 0.736 | 0.0604 | 0.203 | 0.0137 | 4.70 | 4.14 |
| 27 | 128 | 0.750 | 0.0540 | 0.196 | 0.0149 | 4.72 | 4.18 |
| 28 | 128 | 0.735 | 0.0434 | 0.222 | 0.0164 | 4.70 | 4.24 |
| 29 | 128 | 0.697 | 0.0357 | 0.267 | 0.0134 | 4.68 | 4.27 |
| 30 | 128 | 0.655 | 0.0298 | 0.315 | 0.0150 | 4.71 | 4.30 |
| 31 | 128 | 0.661 | 0.0261 | 0.312 | 0.0240 | 4.64 | 4.33 |
| 32 | 128 | 0.696 | 0.0265 | 0.277 | 0.0256 | 4.74 | 4.40 |
| 33 | 128 | 0.628 | 0.0216 | 0.350 | 0.0221 | 4.52 | 4.43 |
| 34 | 128 | 0.373 | 0.0137 | 0.613 | 0.0484 | 4.25 | 4.35 |
| 35 | 128 | 0.641 | 0.00545 | 0.353 | 0.0462 | 2.88 | 4.10 |

## h. Anomalies

- layer 1 alone costs 9.15 nats, 358 times the median layer
- the probe took 2570 of 25200 seconds, over the 10% allowed
