# Digest: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 neurons a layer is 1.04% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 3e-05
- config diff from the parent:
  - data.batch_contexts: 8 -> 2
  - eval.batch_contexts: 8 -> 2
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen3-1.7B
  - optim.accumulate: 1 -> 2
  - optim.train_contexts: 40000 -> 20000
  - trainable.calibration_batches: 16 -> 64

## b. Hypothesis and predictions

**Hypothesis**

Set-up check on the second model (the skill: again whenever the model changes): the baseline's three-value grid. No new method. On 26 Nov the baseline's chosen rate on this model was 1e-4 at 1% and 1e-5 at 5% and 10%.

**Predictions**

- 1e-4 is the best of the three, as on Qwen3-0.6B; if 3e-5 is best the grid is extended down by one value
- still improving at the end (under-trained), as every run on Qwen3-0.6B
- validation not above training by more than 2% (fresh text)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.31% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.544 against train_kl_window_mean 0.572 over the last 10% of steps (-4.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.569 | 0.569 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.535 | 0.535 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.535 | 0.535 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2250: output_share_from_bypass at 90% of its final value
- step 2650: re-mixing matrix at 90% of its final change
- step 2850: bypass matrix at 90% of its final norm
- step 3550: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: best validation_kl on the probe batch: 0.534 nats
- step 5000: kept set never stops changing (final rate 0.267 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.98 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 4.37 | 4.84 | 1790 | 1.00 | 0.0775 | 0.000489 |
| 20 | 3.42 | 3.72 | 1790 | 1.00 | 0.210 | 0.00133 |
| 40 | 2.35 | 2.57 | 1790 | 1.00 | 0.502 | 0.00304 |
| 60 | 1.52 | 1.95 | 1790 | 1.00 | 0.770 | 0.00452 |
| 120 | 1.01 | 1.12 | 1790 | 1.00 | 1.42 | 0.00685 |
| 220 | 0.821 | 0.963 | 1790 | 1.00 | 2.13 | 0.00796 |
| 420 | 0.758 | 0.818 | 1790 | 1.00 | 3.21 | 0.00925 |
| 800 | 0.699 | 0.733 | 1790 | 1.00 | 4.75 | 0.0108 |
| 1450 | 0.645 | 0.679 | 1790 | 1.00 | 6.73 | 0.0123 |
| 2700 | 0.586 | 0.614 | 1790 | 1.00 | 8.94 | 0.0141 |
| 5000 | 0.535 | 0.565 | 1790 | 1.00 | 9.84 | 0.0151 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.627 | 0.109 | 0.264 | 0.0721 | 0.410 | 0.356 |
| 1 | 64.0 | 0.454 | 0.128 | 0.417 | 0.0486 | 0.705 | 0.761 |
| 2 | 64.0 | 0.592 | 0.147 | 0.261 | 0.0576 | 1.30 | 1.13 |
| 3 | 64.0 | 0.519 | 0.114 | 0.367 | 0.0612 | 1.43 | 1.25 |
| 4 | 64.0 | 0.656 | 0.123 | 0.222 | 0.0610 | 1.64 | 1.21 |
| 5 | 64.0 | 0.712 | 0.116 | 0.172 | 0.0590 | 1.49 | 1.18 |
| 6 | 64.0 | 0.745 | 0.111 | 0.144 | 0.0497 | 1.65 | 1.23 |
| 7 | 64.0 | 0.730 | 0.110 | 0.160 | 0.0458 | 1.57 | 1.25 |
| 8 | 64.0 | 0.752 | 0.101 | 0.147 | 0.0395 | 1.59 | 1.27 |
| 9 | 64.0 | 0.702 | 0.0908 | 0.207 | 0.0384 | 1.55 | 1.34 |
| 10 | 64.0 | 0.599 | 0.0715 | 0.330 | 0.0377 | 1.56 | 1.37 |
| 11 | 64.0 | 0.715 | 0.0831 | 0.202 | 0.0307 | 1.50 | 1.41 |
| 12 | 64.0 | 0.734 | 0.0887 | 0.177 | 0.0292 | 1.50 | 1.46 |
| 13 | 64.0 | 0.734 | 0.0861 | 0.179 | 0.0224 | 1.58 | 1.50 |
| 14 | 64.0 | 0.755 | 0.0783 | 0.166 | 0.0214 | 1.63 | 1.54 |
| 15 | 64.0 | 0.704 | 0.0756 | 0.220 | 0.0238 | 1.67 | 1.71 |
| 16 | 64.0 | 0.778 | 0.0469 | 0.175 | 0.0405 | 1.99 | 1.84 |
| 17 | 64.0 | 0.719 | 0.0339 | 0.247 | 0.0218 | 2.14 | 1.83 |
| 18 | 64.0 | 0.720 | 0.0299 | 0.250 | 0.0229 | 2.10 | 1.93 |
| 19 | 64.0 | 0.725 | 0.0212 | 0.254 | 0.0292 | 2.17 | 1.99 |
| 20 | 64.0 | 0.658 | 0.0168 | 0.325 | 0.0220 | 2.43 | 2.34 |
| 21 | 64.0 | 0.659 | 0.0134 | 0.327 | 0.0207 | 2.49 | 2.44 |
| 22 | 64.0 | 0.617 | 0.0114 | 0.372 | 0.0169 | 2.55 | 2.60 |
| 23 | 64.0 | 0.625 | 0.0107 | 0.365 | 0.0160 | 2.65 | 2.59 |
| 24 | 64.0 | 0.535 | 0.00780 | 0.457 | 0.0210 | 2.47 | 2.61 |
| 25 | 64.0 | 0.539 | 0.00636 | 0.455 | 0.0283 | 2.47 | 2.68 |
| 26 | 64.0 | 0.417 | 0.00464 | 0.579 | 0.0408 | 2.24 | 2.71 |
| 27 | 64.0 | 0.376 | 0.00141 | 0.623 | 0.0600 | 1.45 | 2.47 |

## h. Anomalies

- none flagged
