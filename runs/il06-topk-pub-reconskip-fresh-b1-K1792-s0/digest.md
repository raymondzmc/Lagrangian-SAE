# Digest: il06-topk-pub-reconskip-fresh-b1-K1792-s0

## a. Header

- run: il06-topk-pub-reconskip-fresh-b1-K1792-s0
- parent: il06-topk-pub-reconskip-fresh-b1-K1792-s42
- git commit: ed7bc704b4
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: seed 0 (data order 0) in place of 42; the published recipe in the form that did better on seed 42
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

On seed 42 this published form was -0.6% against tuned top-k on validation (0.4277 against 0.4304).
Run so that the step 4 comparison has three seeds.

**Predictions**

- validation KL against this seed's tuned top-k (0.4337) within the one-seed noise line of seed 42's difference
  (-0.6%), i.e. the same reading: level
- the same training shape as seed 42: ahead or level in the middle of training, flat or nearly flat at the end

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.64% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.419 against train_kl_window_mean 0.431 over the last 10% of steps (-2.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.429 | 0.434 [-1.0%] | - | 0.428 [+0.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.420 | 0.424 [-0.9%] | - | 0.415 [+1.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.420 | 0.424 [-0.9%] | - | 0.415 [+1.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3300: output_share_from_bypass at 90% of its final value
- step 3950: re-mixing matrix at 90% of its final change
- step 4050: bypass matrix at 90% of its final norm
- step 4900: best validation_kl on the probe batch: 0.411 nats
- step 5000: kept set never stops changing (final rate 0.389 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000785)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.63 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.27 | 5.06 | 1790 | 1.00 | 0.0136 | 0.000121 |
| 20 | 4.86 | 4.80 | 1790 | 1.00 | 0.0522 | 0.000455 |
| 40 | 3.65 | 3.87 | 1790 | 1.00 | 0.197 | 0.00166 |
| 60 | 2.81 | 2.93 | 1790 | 1.00 | 0.420 | 0.00364 |
| 120 | 1.27 | 1.36 | 1790 | 1.00 | 1.56 | 0.0123 |
| 220 | 0.738 | 0.760 | 1790 | 1.00 | 4.50 | 0.0339 |
| 420 | 0.644 | 0.624 | 1790 | 1.00 | 8.64 | 0.0677 |
| 800 | 0.555 | 0.556 | 1790 | 1.00 | 13.3 | 0.0970 |
| 1450 | 0.504 | 0.518 | 1790 | 1.00 | 18.5 | 0.116 |
| 2700 | 0.458 | 0.475 | 1790 | 1.00 | 25.2 | 0.135 |
| 5000 | 0.420 | 0.418 | 1790 | 1.00 | 33.2 | 0.158 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.596 | 0.396 | 0.00829 | 0.0834 | 5.88 | 3.40 |
| 1 | 64.0 | 0.569 | 0.421 | 0.00926 | 0.0473 | 5.72 | 3.61 |
| 2 | 64.0 | 0.572 | 0.416 | 0.0112 | 0.0624 | 3.78 | 4.41 |
| 3 | 64.0 | 0.608 | 0.384 | 0.00876 | 0.0417 | 5.43 | 5.46 |
| 4 | 64.0 | 0.634 | 0.359 | 0.00703 | 0.0325 | 5.36 | 6.16 |
| 5 | 64.0 | 0.605 | 0.388 | 0.00686 | 0.0314 | 5.52 | 6.58 |
| 6 | 64.0 | 0.612 | 0.382 | 0.00592 | 0.0274 | 5.47 | 7.19 |
| 7 | 64.0 | 0.622 | 0.372 | 0.00569 | 0.0200 | 5.58 | 7.17 |
| 8 | 64.0 | 0.612 | 0.382 | 0.00591 | 0.0172 | 5.51 | 7.28 |
| 9 | 64.0 | 0.614 | 0.379 | 0.00734 | 0.0146 | 5.71 | 7.68 |
| 10 | 64.0 | 0.604 | 0.388 | 0.00832 | 0.0159 | 6.11 | 7.44 |
| 11 | 64.0 | 0.616 | 0.378 | 0.00595 | 0.0146 | 6.45 | 8.57 |
| 12 | 64.0 | 0.588 | 0.405 | 0.00713 | 0.0150 | 6.90 | 9.03 |
| 13 | 64.0 | 0.602 | 0.391 | 0.00682 | 0.0127 | 6.88 | 8.62 |
| 14 | 64.0 | 0.617 | 0.377 | 0.00676 | 0.0126 | 6.85 | 8.29 |
| 15 | 64.0 | 0.620 | 0.372 | 0.00799 | 0.0142 | 7.08 | 8.91 |
| 16 | 64.0 | 0.663 | 0.331 | 0.00578 | 0.0239 | 7.04 | 9.55 |
| 17 | 64.0 | 0.750 | 0.244 | 0.00594 | 0.0163 | 6.63 | 8.23 |
| 18 | 64.0 | 0.748 | 0.246 | 0.00604 | 0.0189 | 6.65 | 8.76 |
| 19 | 64.0 | 0.774 | 0.221 | 0.00529 | 0.0294 | 6.93 | 9.39 |
| 20 | 64.0 | 0.797 | 0.198 | 0.00508 | 0.0238 | 6.56 | 8.94 |
| 21 | 64.0 | 0.861 | 0.136 | 0.00326 | 0.0227 | 6.49 | 8.72 |
| 22 | 64.0 | 0.889 | 0.108 | 0.00253 | 0.0194 | 6.24 | 8.33 |
| 23 | 64.0 | 0.895 | 0.102 | 0.00249 | 0.0188 | 6.27 | 8.21 |
| 24 | 64.0 | 0.915 | 0.0832 | 0.00197 | 0.0196 | 6.45 | 8.52 |
| 25 | 64.0 | 0.913 | 0.0850 | 0.00199 | 0.0288 | 6.71 | 9.16 |
| 26 | 64.0 | 0.899 | 0.0984 | 0.00259 | 0.0384 | 7.28 | 10.3 |
| 27 | 64.0 | 0.971 | 0.0280 | 0.000541 | 0.0303 | 6.81 | 8.57 |

## h. Anomalies

- none flagged
