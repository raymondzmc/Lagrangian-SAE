# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K1152-s42

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-K1152-s42
- parent: none
- git commit: 3864c4c46f
- model: Qwen/Qwen3-8B; K = 1152 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

(no hypothesis.md)

## c. Health flags

- reached the count: no (active_count 1130 against K 1152, -1.9%)
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.52% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.741 against train_kl_window_mean 0.844 over the last 10% of steps (-12.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.834 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.725 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.734 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1130 | - | - | - |
| trained numbers (count) | 1208107008 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 280: spike: one training batch at 3.40 nats against a mean of 1.21 before it
- step 360: output_share_from_bypass at 90% of its final value
- step 1750: spike: one training batch at 3.36 nats against a mean of 1.18 before it
- step 2150: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 3500: spike: one training batch at 3.01 nats against a mean of 0.898 before it
- step 4350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4800: best validation_kl on the probe batch: 0.729 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.372 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 6.44 | - | 957 | 0.455 | 0 | 0 |
| 10 | 5.79 | 5.72 | 1350 | 0.631 | 0.178 | 0.00415 |
| 20 | 5.24 | 5.46 | 1870 | 0.521 | 0.451 | 0.00967 |
| 40 | 1.82 | 2.30 | 1280 | 0.665 | 1.14 | 0.0170 |
| 60 | 1.48 | 1.75 | 1200 | 0.686 | 1.89 | 0.0241 |
| 120 | 1.17 | 1.30 | 1170 | 0.682 | 4.11 | 0.0314 |
| 220 | 1.14 | 1.28 | 1140 | 0.679 | 6.76 | 0.0367 |
| 420 | 1.86 | 1.95 | 1090 | 0.721 | 12.0 | 0.0670 |
| 800 | 1.16 | 1.23 | 1160 | 0.691 | 15.3 | 0.0550 |
| 1450 | 1.09 | 1.13 | 1120 | 0.684 | 19.7 | 0.0599 |
| 2700 | 0.844 | 0.983 | 1120 | 0.663 | 24.5 | 0.0639 |
| 5000 | 0.734 | 0.839 | 1130 | 0.646 | 25.8 | 0.0649 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 29.5 | 0.337 | 0.369 | 0.294 | 0.0969 | 3.06 | 3.14 |
| 1 | 35.9 | 0.325 | 0.462 | 0.214 | 0.0775 | 3.18 | 2.85 |
| 2 | 34.2 | 0.439 | 0.401 | 0.160 | 0.0521 | 3.25 | 2.90 |
| 3 | 34.8 | 0.519 | 0.324 | 0.157 | 0.0243 | 3.49 | 2.96 |
| 4 | 33.8 | 0.443 | 0.248 | 0.309 | 0.0356 | 3.58 | 3.06 |
| 5 | 34.3 | 0.505 | 0.215 | 0.280 | 0.0351 | 3.86 | 3.22 |
| 6 | 32.6 | 0.578 | 0.194 | 0.228 | 0.0593 | 4.05 | 3.28 |
| 7 | 31.8 | 0.617 | 0.235 | 0.148 | 0.0300 | 4.18 | 3.39 |
| 8 | 30.8 | 0.656 | 0.214 | 0.130 | 0.0409 | 4.15 | 3.40 |
| 9 | 30.5 | 0.636 | 0.216 | 0.147 | 0.0392 | 4.01 | 3.40 |
| 10 | 30.5 | 0.615 | 0.216 | 0.168 | 0.0437 | 4.31 | 3.41 |
| 11 | 29.7 | 0.599 | 0.222 | 0.179 | 0.0448 | 4.25 | 3.40 |
| 12 | 30.1 | 0.606 | 0.208 | 0.187 | 0.0428 | 4.26 | 3.42 |
| 13 | 29.9 | 0.615 | 0.226 | 0.159 | 0.0362 | 4.25 | 3.42 |
| 14 | 30.2 | 0.612 | 0.229 | 0.158 | 0.0357 | 4.29 | 3.44 |
| 15 | 30.0 | 0.632 | 0.237 | 0.131 | 0.0361 | 4.35 | 3.45 |
| 16 | 31.0 | 0.588 | 0.209 | 0.203 | 0.0294 | 4.14 | 3.51 |
| 17 | 30.9 | 0.607 | 0.236 | 0.157 | 0.0312 | 4.13 | 3.58 |
| 18 | 32.0 | 0.652 | 0.228 | 0.120 | 0.0295 | 4.20 | 3.60 |
| 19 | 31.6 | 0.608 | 0.193 | 0.200 | 0.0278 | 4.27 | 3.68 |
| 20 | 30.8 | 0.667 | 0.197 | 0.136 | 0.0274 | 4.52 | 3.72 |
| 21 | 31.1 | 0.721 | 0.184 | 0.0945 | 0.0345 | 4.54 | 3.76 |
| 22 | 30.4 | 0.717 | 0.141 | 0.142 | 0.0429 | 4.66 | 3.93 |
| 23 | 29.9 | 0.696 | 0.109 | 0.195 | 0.0434 | 4.79 | 4.03 |
| 24 | 29.7 | 0.656 | 0.0880 | 0.256 | 0.0351 | 4.74 | 4.14 |
| 25 | 30.8 | 0.710 | 0.0855 | 0.205 | 0.0314 | 4.87 | 4.23 |
| 26 | 31.0 | 0.683 | 0.0790 | 0.238 | 0.0315 | 4.89 | 4.31 |
| 27 | 30.8 | 0.689 | 0.0752 | 0.236 | 0.0342 | 4.92 | 4.41 |
| 28 | 31.0 | 0.667 | 0.0638 | 0.269 | 0.0361 | 4.90 | 4.49 |
| 29 | 30.7 | 0.620 | 0.0560 | 0.324 | 0.0307 | 4.92 | 4.54 |
| 30 | 29.3 | 0.566 | 0.0485 | 0.385 | 0.0316 | 4.92 | 4.60 |
| 31 | 29.9 | 0.567 | 0.0441 | 0.389 | 0.0479 | 4.85 | 4.65 |
| 32 | 31.3 | 0.608 | 0.0436 | 0.348 | 0.0379 | 4.95 | 4.78 |
| 33 | 30.6 | 0.531 | 0.0352 | 0.434 | 0.0333 | 4.62 | 4.83 |
| 34 | 32.7 | 0.284 | 0.0185 | 0.697 | 0.0713 | 4.31 | 4.77 |
| 35 | 35.6 | 0.527 | 0.00787 | 0.465 | 0.178 | 2.79 | 4.54 |

## h. Anomalies

- the probe took 2770 of 25800 seconds, over the 10% allowed
