# Digest: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 442ed46a15
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: Qwen3-1.7B in place of Qwen3-0.6B (64 neurons a layer is 1.04% of a layer); 5,000 updates of two half-batches of 2 contexts on 20,000 fresh contexts; the correction at 0.0001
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
- NaN or spike: yes (0 non-finite values, 13 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -4.34% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.525 against train_kl_window_mean 0.557 over the last 10% of steps (-5.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.548 | 0.548 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.510 | 0.510 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.510 | 0.510 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | - |
| trained numbers (count) | 234938368 | 234938368 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2150: output_share_from_bypass at 90% of its final value
- step 2450: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 3650: spike: one training batch at 1.96 nats against a mean of 0.586 before it
- step 4200: spike: one training batch at 2.01 nats against a mean of 0.577 before it
- step 4700: spike: one training batch at 1.71 nats against a mean of 0.555 before it
- step 5000: best validation_kl on the probe batch: 0.510 nats
- step 5000: kept set never stops changing (final rate 0.276 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000115)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.98 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 4.03 | 4.39 | 1790 | 1.00 | 0.252 | 0.00160 |
| 20 | 3.45 | 3.38 | 1790 | 1.00 | 0.602 | 0.00336 |
| 40 | 1.99 | 1.90 | 1790 | 1.00 | 1.23 | 0.00641 |
| 60 | 1.42 | 1.45 | 1790 | 1.00 | 1.76 | 0.00785 |
| 120 | 0.873 | 0.975 | 1790 | 1.00 | 3.45 | 0.00924 |
| 220 | 0.777 | 0.875 | 1790 | 1.00 | 5.71 | 0.0108 |
| 420 | 0.731 | 0.758 | 1790 | 1.00 | 8.94 | 0.0126 |
| 800 | 0.661 | 0.718 | 1790 | 1.00 | 13.5 | 0.0152 |
| 1450 | 0.645 | 0.687 | 1790 | 1.00 | 19.2 | 0.0183 |
| 2700 | 0.600 | 0.686 | 1790 | 1.00 | 25.3 | 0.0221 |
| 5000 | 0.510 | 0.545 | 1790 | 1.00 | 27.2 | 0.0232 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.594 | 0.161 | 0.245 | 0.0607 | 1.01 | 0.915 |
| 1 | 64.0 | 0.466 | 0.186 | 0.348 | 0.0506 | 2.15 | 2.14 |
| 2 | 64.0 | 0.559 | 0.234 | 0.207 | 0.0685 | 4.05 | 3.16 |
| 3 | 64.0 | 0.516 | 0.191 | 0.293 | 0.0708 | 4.43 | 3.50 |
| 4 | 64.0 | 0.639 | 0.192 | 0.170 | 0.0636 | 4.80 | 3.34 |
| 5 | 64.0 | 0.688 | 0.178 | 0.134 | 0.0586 | 4.42 | 3.22 |
| 6 | 64.0 | 0.717 | 0.168 | 0.115 | 0.0480 | 4.91 | 3.28 |
| 7 | 64.0 | 0.707 | 0.163 | 0.130 | 0.0469 | 4.63 | 3.30 |
| 8 | 64.0 | 0.727 | 0.151 | 0.122 | 0.0410 | 4.68 | 3.32 |
| 9 | 64.0 | 0.696 | 0.133 | 0.171 | 0.0405 | 4.57 | 3.47 |
| 10 | 64.0 | 0.623 | 0.103 | 0.274 | 0.0392 | 4.43 | 3.54 |
| 11 | 64.0 | 0.716 | 0.118 | 0.166 | 0.0323 | 4.36 | 3.65 |
| 12 | 64.0 | 0.733 | 0.122 | 0.145 | 0.0305 | 4.36 | 3.83 |
| 13 | 64.0 | 0.735 | 0.117 | 0.148 | 0.0233 | 4.61 | 3.88 |
| 14 | 64.0 | 0.756 | 0.105 | 0.139 | 0.0222 | 4.68 | 3.99 |
| 15 | 64.0 | 0.720 | 0.0980 | 0.182 | 0.0261 | 4.67 | 4.37 |
| 16 | 64.0 | 0.777 | 0.0632 | 0.160 | 0.0419 | 5.24 | 4.62 |
| 17 | 64.0 | 0.744 | 0.0482 | 0.207 | 0.0244 | 5.48 | 4.63 |
| 18 | 64.0 | 0.747 | 0.0419 | 0.211 | 0.0251 | 5.48 | 4.86 |
| 19 | 64.0 | 0.756 | 0.0300 | 0.214 | 0.0315 | 5.61 | 5.07 |
| 20 | 64.0 | 0.695 | 0.0253 | 0.279 | 0.0265 | 6.32 | 6.00 |
| 21 | 64.0 | 0.696 | 0.0207 | 0.283 | 0.0236 | 6.51 | 6.27 |
| 22 | 64.0 | 0.656 | 0.0181 | 0.326 | 0.0216 | 6.76 | 6.71 |
| 23 | 64.0 | 0.655 | 0.0176 | 0.327 | 0.0193 | 6.99 | 6.73 |
| 24 | 64.0 | 0.565 | 0.0130 | 0.422 | 0.0236 | 6.64 | 6.81 |
| 25 | 64.0 | 0.558 | 0.0115 | 0.430 | 0.0312 | 6.76 | 7.00 |
| 26 | 64.0 | 0.419 | 0.00965 | 0.571 | 0.0538 | 6.18 | 7.09 |
| 27 | 64.0 | 0.437 | 0.00372 | 0.559 | 0.0975 | 4.30 | 6.74 |

## h. Anomalies

- none flagged
