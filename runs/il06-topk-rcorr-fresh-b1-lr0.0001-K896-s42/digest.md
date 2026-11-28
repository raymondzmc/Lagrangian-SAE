# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: de645c3790
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: 32 neurons a layer (K = 896) in place of 64; the rate 1e-4 is not tuned at this count
- config diff from the parent:
  - eval.matched.target_l0: 1792.0 -> 896.0
  - trainable.mask.k: [64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, 64, ... -> [32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, 32, ...

## b. Hypothesis and predictions

**Hypothesis**

Reference at 32 a layer, where done asks only that the method be not worse on average.

**Predictions**

- near the old-text run of wave 1 (0.549)

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.55% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.533 against train_kl_window_mean 0.542 over the last 10% of steps (-1.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.548 | 0.548 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.529 | 0.529 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.529 | 0.529 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 950: spike: one training batch at 1.61 nats against a mean of 0.779 before it
- step 2300: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2600: bypass matrix at 90% of its final norm
- step 4900: best validation_kl on the probe batch: 0.524 nats
- step 4950: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.243 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.95 | - | 896 | 1.00 | 0 | 0 |
| 10 | 3.18 | 3.28 | 896 | 1.00 | 0.163 | 0.00405 |
| 20 | 2.32 | 2.60 | 896 | 1.00 | 0.429 | 0.00996 |
| 40 | 1.44 | 1.58 | 896 | 1.00 | 0.930 | 0.0191 |
| 60 | 1.20 | 1.25 | 896 | 1.00 | 1.33 | 0.0221 |
| 120 | 1.01 | 1.01 | 896 | 1.00 | 2.64 | 0.0287 |
| 220 | 0.908 | 0.903 | 896 | 1.00 | 4.34 | 0.0356 |
| 420 | 0.838 | 0.811 | 896 | 1.00 | 6.71 | 0.0428 |
| 800 | 0.729 | 0.762 | 896 | 1.00 | 10.00 | 0.0528 |
| 1450 | 0.700 | 0.715 | 896 | 1.00 | 14.1 | 0.0646 |
| 2700 | 0.621 | 0.631 | 896 | 1.00 | 17.9 | 0.0750 |
| 5000 | 0.529 | 0.546 | 896 | 1.00 | 19.5 | 0.0806 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.0 | 0.442 | 0.355 | 0.203 | 0.109 | 2.44 | 2.06 |
| 1 | 32.0 | 0.420 | 0.307 | 0.273 | 0.239 | 2.76 | 2.09 |
| 2 | 32.0 | 0.434 | 0.321 | 0.244 | 0.0977 | 2.98 | 2.45 |
| 3 | 32.0 | 0.516 | 0.270 | 0.214 | 0.0831 | 3.29 | 2.60 |
| 4 | 32.0 | 0.585 | 0.263 | 0.151 | 0.0722 | 3.34 | 2.60 |
| 5 | 32.0 | 0.576 | 0.269 | 0.155 | 0.0651 | 3.33 | 2.54 |
| 6 | 32.0 | 0.629 | 0.260 | 0.111 | 0.0608 | 3.52 | 2.60 |
| 7 | 32.0 | 0.620 | 0.245 | 0.135 | 0.0457 | 3.45 | 2.63 |
| 8 | 32.0 | 0.618 | 0.244 | 0.138 | 0.0390 | 3.47 | 2.62 |
| 9 | 32.0 | 0.597 | 0.230 | 0.173 | 0.0396 | 3.28 | 2.67 |
| 10 | 32.0 | 0.533 | 0.216 | 0.251 | 0.0391 | 3.20 | 2.77 |
| 11 | 32.0 | 0.577 | 0.237 | 0.186 | 0.0350 | 3.23 | 2.82 |
| 12 | 32.0 | 0.576 | 0.232 | 0.191 | 0.0300 | 3.26 | 2.88 |
| 13 | 32.0 | 0.582 | 0.233 | 0.185 | 0.0269 | 3.33 | 2.97 |
| 14 | 32.0 | 0.589 | 0.225 | 0.186 | 0.0285 | 3.36 | 3.05 |
| 15 | 32.0 | 0.554 | 0.207 | 0.239 | 0.0357 | 3.38 | 3.23 |
| 16 | 32.0 | 0.619 | 0.168 | 0.213 | 0.0552 | 3.48 | 3.44 |
| 17 | 32.0 | 0.659 | 0.125 | 0.215 | 0.0359 | 3.91 | 3.57 |
| 18 | 32.0 | 0.643 | 0.125 | 0.232 | 0.0398 | 3.93 | 3.87 |
| 19 | 32.0 | 0.631 | 0.104 | 0.265 | 0.0567 | 3.83 | 4.15 |
| 20 | 32.0 | 0.594 | 0.0899 | 0.316 | 0.0479 | 4.20 | 4.39 |
| 21 | 32.0 | 0.583 | 0.0688 | 0.349 | 0.0463 | 4.31 | 4.63 |
| 22 | 32.0 | 0.545 | 0.0616 | 0.393 | 0.0385 | 4.51 | 4.75 |
| 23 | 32.0 | 0.571 | 0.0601 | 0.369 | 0.0387 | 4.71 | 4.88 |
| 24 | 32.0 | 0.516 | 0.0473 | 0.437 | 0.0363 | 4.67 | 5.05 |
| 25 | 32.0 | 0.512 | 0.0497 | 0.439 | 0.0454 | 4.74 | 5.33 |
| 26 | 32.0 | 0.509 | 0.0450 | 0.446 | 0.0698 | 4.52 | 5.56 |
| 27 | 32.0 | 0.392 | 0.0173 | 0.591 | 0.0841 | 3.13 | 5.37 |

## h. Anomalies

- layer 1 alone costs 0.239 nats, 5.23 times the median layer
