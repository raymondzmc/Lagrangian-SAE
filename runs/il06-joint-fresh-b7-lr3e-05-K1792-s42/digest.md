# Digest: il06-joint-fresh-b7-lr3e-05-K1792-s42

## a. Header

- run: il06-joint-fresh-b7-lr3e-05-K1792-s42
- parent: il06-joint-fresh-b4-lr3e-05-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 37125 steps; mask kind threshold; correction recon_skip
- change from the parent: 297,000 contexts in place of 160,000: every context of the pool once
- config diff from the parent:
  - optim.train_contexts: 160000 -> 297000
  - trainable.mask.average_from_step: 19000 -> 35269

## b. Hypothesis and predictions

**Hypothesis**

B4's last leg for the joint arm. Its lead over the baseline was 11.5%, 14.7% and 11.0% at 1, 2 and 4 times the tokens (each arm at its best rate).

**Predictions**

- lower than at 4 times (0.3146)
- lead over il06-topk-rcorr-fresh-b7-lr3e-05-K1792-s42 between 9% and 16% again: the ordering of 5,000 steps holds to the longest run
- if the lead falls under 4.3% (the line for one seed), the selection's value does not survive the baseline's convergence

## c. Health flags

- reached the count: yes (active_count 1783 against K 1792, -0.5%)
- NaN or spike: yes (0 non-finite values, 19 of 782 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.65% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.281 against train_kl_window_mean 0.287 over the last 10% of steps (-1.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.286 | 0.327 [-12.7%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.279 | 0.323 [-13.5%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.279 | 0.323 [-13.8%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1783 | 1792 | - | - |
| trained numbers (count) | 58834944 | 58748928 | - | - |
| training steps (count) | 37125 | 37125 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 7650: selection numbers at 90% of their final movement
- step 7850: spike: one training batch at 2.01 nats against a mean of 0.426 before it
- step 13650: spike: one training batch at 1.19 nats against a mean of 0.375 before it
- step 16000: output_share_from_bypass at 90% of its final value
- step 17550: re-mixing matrix at 90% of its final change
- step 18500: bypass matrix at 90% of its final norm
- step 25050: correction_update_to_weight_ratio under 1e-4 from here on
- step 34850: spike: one training batch at 0.951 nats against a mean of 0.287 before it
- step 36550: best validation_kl on the probe batch: 0.276 nats
- step 37050: active_count within 1% of K from here on
- step 37125: multiplier within 1% of its final value (0.142) from here on
- step 37125: kept set never stops changing (final rate 0.321 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 4.33 | 4.19 | 3480 | 0.800 | 0.00557 | 0.189 | 0.0602 | 0.00179 |
| 20 | 3.38 | 3.31 | 4390 | 2.65 | 0.0181 | 0.191 | 0.160 | 0.00408 |
| 50 | 1.44 | 1.55 | 2560 | 4.21 | 0.134 | 0.274 | 0.447 | 0.0103 |
| 120 | 0.948 | 0.968 | 1700 | 4.05 | 0.376 | 0.333 | 1.02 | 0.0182 |
| 270 | 0.748 | 0.754 | 1680 | 3.32 | 0.458 | 0.360 | 1.70 | 0.0219 |
| 600 | 0.617 | 0.638 | 1770 | 1.80 | 0.576 | 0.382 | 2.73 | 0.0255 |
| 1400 | 0.532 | 0.523 | 1800 | 0.326 | 0.752 | 0.392 | 4.55 | 0.0319 |
| 3150 | 0.439 | 0.462 | 1820 | 0.265 | 1.02 | 0.385 | 7.47 | 0.0423 |
| 7150 | 0.416 | 0.423 | 1780 | 0.147 | 1.42 | 0.369 | 12.2 | 0.0577 |
| 16300 | 0.369 | 0.376 | 1770 | 0.139 | 1.72 | 0.367 | 17.6 | 0.0753 |
| 37125 | 0.279 | 0.292 | 1780 | 0.142 | 1.61 | 0.381 | 20.0 | 0.0831 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 33.1 | 0.433 | 0.354 | 0.213 | 0.0959 | 0.879 | 3.13 | 2.25 |
| 1 | 16.3 | 0.362 | 0.329 | 0.309 | 0.0715 | 1.78 | 3.22 | 2.51 |
| 2 | 19.1 | 0.383 | 0.337 | 0.280 | 0.0760 | 1.51 | 3.40 | 2.70 |
| 3 | 18.7 | 0.461 | 0.298 | 0.241 | 0.0725 | 1.67 | 3.55 | 2.99 |
| 4 | 20.4 | 0.523 | 0.296 | 0.181 | 0.0678 | 1.66 | 3.60 | 3.16 |
| 5 | 25.5 | 0.501 | 0.312 | 0.187 | 0.0615 | 1.39 | 3.69 | 3.16 |
| 6 | 29.3 | 0.555 | 0.318 | 0.128 | 0.0577 | 1.32 | 3.88 | 3.33 |
| 7 | 26.0 | 0.550 | 0.296 | 0.153 | 0.0415 | 1.36 | 3.86 | 3.41 |
| 8 | 28.2 | 0.535 | 0.308 | 0.157 | 0.0393 | 1.30 | 3.97 | 3.44 |
| 9 | 29.5 | 0.506 | 0.291 | 0.203 | 0.0377 | 1.28 | 3.83 | 3.60 |
| 10 | 32.5 | 0.468 | 0.258 | 0.274 | 0.0363 | 1.27 | 3.71 | 3.75 |
| 11 | 31.1 | 0.483 | 0.301 | 0.216 | 0.0325 | 1.24 | 3.96 | 3.88 |
| 12 | 28.6 | 0.484 | 0.308 | 0.209 | 0.0315 | 1.23 | 4.01 | 4.01 |
| 13 | 28.2 | 0.498 | 0.293 | 0.209 | 0.0267 | 1.25 | 4.03 | 4.14 |
| 14 | 33.8 | 0.515 | 0.283 | 0.202 | 0.0284 | 1.24 | 4.07 | 4.25 |
| 15 | 41.5 | 0.501 | 0.252 | 0.247 | 0.0339 | 1.20 | 4.09 | 4.43 |
| 16 | 86.8 | 0.616 | 0.185 | 0.199 | 0.0335 | 1.21 | 3.90 | 4.71 |
| 17 | 69.2 | 0.645 | 0.145 | 0.210 | 0.0265 | 1.32 | 4.20 | 4.77 |
| 18 | 95.1 | 0.652 | 0.140 | 0.208 | 0.0259 | 1.48 | 4.23 | 4.98 |
| 19 | 130 | 0.674 | 0.106 | 0.220 | 0.0261 | 1.51 | 4.04 | 5.15 |
| 20 | 126 | 0.647 | 0.0907 | 0.262 | 0.0202 | 1.71 | 3.91 | 5.10 |
| 21 | 129 | 0.639 | 0.0642 | 0.297 | 0.0178 | 2.32 | 3.81 | 5.05 |
| 22 | 102 | 0.598 | 0.0590 | 0.343 | 0.0139 | 2.99 | 3.68 | 4.83 |
| 23 | 92.5 | 0.617 | 0.0560 | 0.327 | 0.0123 | 3.72 | 3.77 | 4.71 |
| 24 | 97.9 | 0.566 | 0.0464 | 0.387 | 0.0123 | 3.69 | 3.75 | 4.75 |
| 25 | 124 | 0.578 | 0.0480 | 0.374 | 0.0119 | 3.12 | 3.79 | 4.93 |
| 26 | 172 | 0.600 | 0.0395 | 0.361 | 0.0152 | 2.75 | 3.69 | 5.26 |
| 27 | 117 | 0.375 | 0.0163 | 0.609 | 0.0227 | 4.33 | 2.76 | 5.46 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
