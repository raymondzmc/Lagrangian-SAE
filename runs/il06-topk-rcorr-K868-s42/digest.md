# Digest: il06-topk-rcorr-K868-s42

## a. Header

- run: il06-topk-rcorr-K868-s42
- parent: nq06-topk-uniform+rcorr-lr0.0001-K868-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 868 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the tuned baseline of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

Reference run at 1%: uniform top-k with the trained correction. It should reproduce the run of 26 Nov and show how fast the correction fits and how much of each layer's output the bypass carries (explanation B of round 1).

**Predictions**

- validation KL at exactly K within 2% of the run of 26 Nov (same config and seed)
- correction_recon_change_from_start and correction_skip_norm reach 90% of their final value before step 2500
- output_share_from_bypass is higher at 1% and 5% than at 30% (B); if it is under 0.2 at 5%, B is weakened
- still improving at the end: no (if yes, every arm is under-trained and round 2 must lengthen all of them)

## c. Health flags

- reached the count: yes (active_count 868.0 against K 868.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.49% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.551 against train_kl_window_mean 0.564 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.557 | 0.557 [+0.0%] | 1.44 [-61.3%] | 0.471 (at its own count, 400 contexts) [+18.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.547 | 0.547 [+0.0%] | 1.41 [-61.3%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.547 | 0.547 [+0.0%] | 1.41 [-61.2%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 868.0 | 868.0 | 856.5 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2400: output_share_from_bypass at 90% of its final value
- step 2550: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.54 nats against a mean of 0.663 before it
- step 4850: best validation_kl on the probe batch: 0.540 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.242 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.02 | - | 868 | 1.00 | 0 | 0 |
| 10 | 3.19 | 3.41 | 868 | 1.00 | 0.162 | 0.00412 |
| 20 | 2.53 | 2.71 | 868 | 1.00 | 0.431 | 0.00966 |
| 40 | 1.49 | 1.58 | 868 | 1.00 | 0.917 | 0.0190 |
| 60 | 1.25 | 1.33 | 868 | 1.00 | 1.31 | 0.0224 |
| 120 | 1.05 | 1.07 | 868 | 1.00 | 2.58 | 0.0287 |
| 220 | 0.914 | 0.921 | 868 | 1.00 | 4.20 | 0.0351 |
| 420 | 0.881 | 0.834 | 868 | 1.00 | 7.04 | 0.0452 |
| 800 | 0.766 | 0.788 | 868 | 1.00 | 10.2 | 0.0536 |
| 1450 | 0.732 | 0.719 | 868 | 1.00 | 14.0 | 0.0646 |
| 2700 | 0.636 | 0.670 | 868 | 1.00 | 17.8 | 0.0751 |
| 5000 | 0.547 | 0.574 | 868 | 1.00 | 19.3 | 0.0803 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 31.0 | 0.431 | 0.370 | 0.199 | 0.117 | 2.66 | 2.28 |
| 1 | 31.0 | 0.417 | 0.312 | 0.271 | 0.153 | 2.68 | 2.20 |
| 2 | 31.0 | 0.451 | 0.326 | 0.223 | 0.0911 | 2.91 | 2.44 |
| 3 | 31.0 | 0.521 | 0.265 | 0.214 | 0.0829 | 3.22 | 2.57 |
| 4 | 31.0 | 0.584 | 0.261 | 0.156 | 0.0755 | 3.30 | 2.59 |
| 5 | 31.0 | 0.578 | 0.265 | 0.157 | 0.0635 | 3.27 | 2.53 |
| 6 | 31.0 | 0.634 | 0.256 | 0.111 | 0.0622 | 3.43 | 2.59 |
| 7 | 31.0 | 0.622 | 0.243 | 0.135 | 0.0469 | 3.38 | 2.62 |
| 8 | 31.0 | 0.616 | 0.245 | 0.139 | 0.0375 | 3.40 | 2.61 |
| 9 | 31.0 | 0.594 | 0.229 | 0.177 | 0.0390 | 3.21 | 2.66 |
| 10 | 31.0 | 0.536 | 0.212 | 0.252 | 0.0385 | 3.14 | 2.75 |
| 11 | 31.0 | 0.577 | 0.235 | 0.188 | 0.0351 | 3.17 | 2.80 |
| 12 | 31.0 | 0.576 | 0.231 | 0.192 | 0.0303 | 3.20 | 2.86 |
| 13 | 31.0 | 0.582 | 0.232 | 0.186 | 0.0270 | 3.27 | 2.96 |
| 14 | 31.0 | 0.592 | 0.223 | 0.185 | 0.0288 | 3.31 | 3.03 |
| 15 | 31.0 | 0.556 | 0.205 | 0.239 | 0.0359 | 3.34 | 3.20 |
| 16 | 31.0 | 0.623 | 0.167 | 0.210 | 0.0554 | 3.39 | 3.39 |
| 17 | 31.0 | 0.658 | 0.124 | 0.218 | 0.0365 | 3.84 | 3.51 |
| 18 | 31.0 | 0.642 | 0.124 | 0.233 | 0.0401 | 3.84 | 3.83 |
| 19 | 31.0 | 0.629 | 0.102 | 0.269 | 0.0575 | 3.82 | 4.11 |
| 20 | 31.0 | 0.595 | 0.0893 | 0.315 | 0.0488 | 4.21 | 4.37 |
| 21 | 31.0 | 0.582 | 0.0694 | 0.349 | 0.0462 | 4.32 | 4.67 |
| 22 | 31.0 | 0.544 | 0.0615 | 0.395 | 0.0383 | 4.55 | 4.80 |
| 23 | 31.0 | 0.568 | 0.0605 | 0.372 | 0.0409 | 4.75 | 4.92 |
| 24 | 31.0 | 0.510 | 0.0476 | 0.442 | 0.0377 | 4.69 | 5.08 |
| 25 | 31.0 | 0.518 | 0.0503 | 0.432 | 0.0462 | 4.73 | 5.33 |
| 26 | 31.0 | 0.509 | 0.0449 | 0.446 | 0.0705 | 4.55 | 5.58 |
| 27 | 31.0 | 0.388 | 0.0174 | 0.594 | 0.0886 | 3.12 | 5.41 |

## h. Anomalies

- none flagged
