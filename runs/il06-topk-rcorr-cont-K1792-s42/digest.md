# Digest: il06-topk-rcorr-cont-K1792-s42

## a. Header

- run: il06-topk-rcorr-cont-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: starts from the finished baseline and trains 40,000 more contexts (another order) at a constant 1e-5, the rate the first run ended on; no second warm-up
- config diff from the parent:
  - data.order_seed: 42 -> 43
  - optim.lr: 0.0001 -> 1e-05
  - optim.schedule: cosine -> constant
  - run.init_from: None -> starts/il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
  - trainable.init_correction: False -> True

## b. Hypothesis and predictions

**Hypothesis**

The baseline's side of the warm-start pair: what 40,000 more contexts at the floor rate are worth. Round 2's warm start warmed the rate up again and gained nothing.

**Predictions**

- probe KL at step 0 equals the finished baseline's last value and never rises above it by more than 3%
- ends below 0.4304; the baseline at 80,000 contexts on one schedule is at 0.3978

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.41% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.386 against train_kl_window_mean 0.395 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.400 | 0.400 [+0.0%] | - | 0.430 [-7.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.385 | 0.385 [+0.0%] | - | 0.422 [-8.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.385 | 0.385 [+0.0%] | - | 0.422 [-8.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 0: re-mixing matrix at 90% of its final change
- step 0: bypass matrix at 90% of its final norm
- step 0: output_share_from_bypass at 90% of its final value
- step 4650: best validation_kl on the probe batch: 0.381 nats
- step 5000: kept set never stops changing (final rate 0.232 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000103)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.422 | - | 1790 | 1.00 | 18.4 | 0.0701 |
| 10 | 0.424 | 0.421 | 1790 | 1.00 | 18.4 | 0.0702 |
| 20 | 0.426 | 0.427 | 1790 | 1.00 | 18.4 | 0.0702 |
| 40 | 0.422 | 0.417 | 1790 | 1.00 | 18.4 | 0.0700 |
| 60 | 0.421 | 0.425 | 1790 | 1.00 | 18.4 | 0.0702 |
| 120 | 0.419 | 0.415 | 1790 | 1.00 | 18.4 | 0.0702 |
| 220 | 0.422 | 0.423 | 1790 | 1.00 | 18.5 | 0.0704 |
| 420 | 0.416 | 0.428 | 1790 | 1.00 | 18.5 | 0.0703 |
| 800 | 0.420 | 0.420 | 1790 | 1.00 | 18.5 | 0.0706 |
| 1450 | 0.409 | 0.413 | 1790 | 1.00 | 18.6 | 0.0710 |
| 2700 | 0.394 | 0.396 | 1790 | 1.00 | 18.8 | 0.0720 |
| 5000 | 0.385 | 0.402 | 1790 | 1.00 | 19.2 | 0.0733 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.466 | 0.331 | 0.203 | 0.0909 | 2.63 | 2.05 |
| 1 | 64.0 | 0.427 | 0.298 | 0.275 | 0.0751 | 2.96 | 2.31 |
| 2 | 64.0 | 0.454 | 0.303 | 0.243 | 0.0787 | 3.20 | 2.58 |
| 3 | 64.0 | 0.528 | 0.261 | 0.212 | 0.0671 | 3.29 | 2.70 |
| 4 | 64.0 | 0.589 | 0.258 | 0.153 | 0.0621 | 3.35 | 2.73 |
| 5 | 64.0 | 0.590 | 0.259 | 0.151 | 0.0551 | 3.35 | 2.68 |
| 6 | 64.0 | 0.639 | 0.253 | 0.108 | 0.0536 | 3.51 | 2.76 |
| 7 | 64.0 | 0.633 | 0.236 | 0.132 | 0.0378 | 3.45 | 2.79 |
| 8 | 64.0 | 0.631 | 0.236 | 0.133 | 0.0342 | 3.56 | 2.77 |
| 9 | 64.0 | 0.613 | 0.219 | 0.167 | 0.0306 | 3.38 | 2.81 |
| 10 | 64.0 | 0.559 | 0.204 | 0.237 | 0.0316 | 3.29 | 2.90 |
| 11 | 64.0 | 0.611 | 0.217 | 0.172 | 0.0284 | 3.37 | 2.95 |
| 12 | 64.0 | 0.605 | 0.212 | 0.183 | 0.0259 | 3.42 | 3.00 |
| 13 | 64.0 | 0.612 | 0.214 | 0.173 | 0.0224 | 3.48 | 3.10 |
| 14 | 64.0 | 0.621 | 0.204 | 0.174 | 0.0237 | 3.48 | 3.18 |
| 15 | 64.0 | 0.589 | 0.187 | 0.225 | 0.0295 | 3.49 | 3.35 |
| 16 | 64.0 | 0.656 | 0.152 | 0.193 | 0.0402 | 3.48 | 3.58 |
| 17 | 64.0 | 0.676 | 0.119 | 0.206 | 0.0278 | 3.84 | 3.68 |
| 18 | 64.0 | 0.670 | 0.116 | 0.215 | 0.0307 | 3.85 | 3.88 |
| 19 | 64.0 | 0.664 | 0.0940 | 0.242 | 0.0424 | 3.77 | 4.12 |
| 20 | 64.0 | 0.630 | 0.0807 | 0.289 | 0.0342 | 3.92 | 4.27 |
| 21 | 64.0 | 0.619 | 0.0602 | 0.321 | 0.0305 | 3.97 | 4.40 |
| 22 | 64.0 | 0.584 | 0.0528 | 0.364 | 0.0243 | 4.13 | 4.41 |
| 23 | 64.0 | 0.609 | 0.0506 | 0.340 | 0.0225 | 4.34 | 4.45 |
| 24 | 64.0 | 0.553 | 0.0404 | 0.406 | 0.0241 | 4.37 | 4.58 |
| 25 | 64.0 | 0.557 | 0.0435 | 0.399 | 0.0314 | 4.44 | 4.82 |
| 26 | 64.0 | 0.567 | 0.0400 | 0.393 | 0.0454 | 4.24 | 5.06 |
| 27 | 64.0 | 0.405 | 0.0158 | 0.579 | 0.0553 | 3.11 | 4.85 |

## h. Anomalies

- none flagged
