# Digest: il06-topk-rcorr-warm-K4312-s42

## a. Header

- run: il06-topk-rcorr-warm-K4312-s42
- parent: il06-topk-rcorr-K4312-s42
- git commit: f3d3213e79
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: starts from the finished baseline (its trained correction) and trains 5,000 more steps on the same schedule
- config diff from the parent:
  - run.init_from: None -> starts/il06-topk-rcorr-K4312-s42
  - trainable.init_correction: False -> True

## b. Hypothesis and predictions

**Hypothesis**

The baseline for the warm-start pair: whatever a second 5,000 steps from the finished correction is worth.

**Predictions**

- validation_kl at step 0 equals the finished baseline's probe value (0.294)
- the restart at the full rate 1e-4 first makes it worse, then better: probe KL above 0.294 for the first 1,000 steps
- ends below 0.309 at exactly K; about as low as il06-topk-rcorr-10k-K4312-s42 if length is what matters

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.16% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.300 against train_kl_window_mean 0.308 over the last 10% of steps (-2.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.315 | 0.309 [+1.8%] | 0.611 [-48.4%] | 0.297 [+6.1%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.299 | 0.294 [+1.7%] | 0.590 [-49.3%] | 0.289 [+3.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.299 | 0.294 [+1.7%] | 0.600 [-50.1%] | 0.289 [+3.6%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58748928 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 10: best validation_kl on the probe batch: 0.293 nats
- step 1200: output_share_from_bypass at 90% of its final value
- step 1450: spike: one training batch at 1.79 nats against a mean of 0.363 before it
- step 1500: re-mixing matrix at 90% of its final change
- step 1550: bypass matrix at 90% of its final norm
- step 1700: spike: one training batch at 1.40 nats against a mean of 0.359 before it
- step 3050: spike: one training batch at 1.62 nats against a mean of 0.322 before it
- step 4550: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.169 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.294 | - | 4310 | 1.00 | 17.6 | 0.0615 |
| 10 | 0.293 | 0.316 | 4310 | 1.00 | 17.6 | 0.0615 |
| 20 | 0.294 | 0.303 | 4310 | 1.00 | 17.6 | 0.0615 |
| 40 | 0.298 | 0.301 | 4310 | 1.00 | 17.6 | 0.0616 |
| 60 | 0.308 | 0.322 | 4310 | 1.00 | 17.6 | 0.0617 |
| 120 | 0.359 | 0.328 | 4310 | 1.00 | 17.9 | 0.0623 |
| 220 | 0.394 | 0.344 | 4310 | 1.00 | 18.6 | 0.0643 |
| 420 | 0.435 | 0.380 | 4310 | 1.00 | 20.1 | 0.0681 |
| 800 | 0.397 | 0.377 | 4310 | 1.00 | 22.2 | 0.0729 |
| 1450 | 0.403 | 0.389 | 4310 | 1.00 | 24.7 | 0.0770 |
| 2700 | 0.344 | 0.334 | 4310 | 1.00 | 27.0 | 0.0824 |
| 5000 | 0.299 | 0.315 | 4310 | 1.00 | 27.6 | 0.0842 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.388 | 0.461 | 0.151 | 0.153 | 5.31 | 4.21 |
| 1 | 154 | 0.425 | 0.386 | 0.190 | 0.109 | 5.22 | 3.95 |
| 2 | 154 | 0.660 | 0.234 | 0.107 | 0.0937 | 5.27 | 4.09 |
| 3 | 154 | 0.527 | 0.314 | 0.158 | 0.0865 | 5.26 | 4.31 |
| 4 | 154 | 0.583 | 0.299 | 0.119 | 0.0766 | 5.12 | 4.45 |
| 5 | 154 | 0.575 | 0.307 | 0.118 | 0.0738 | 5.28 | 4.41 |
| 6 | 154 | 0.618 | 0.297 | 0.0848 | 0.0617 | 5.45 | 4.56 |
| 7 | 154 | 0.612 | 0.283 | 0.104 | 0.0460 | 5.48 | 4.58 |
| 8 | 154 | 0.610 | 0.284 | 0.107 | 0.0424 | 5.53 | 4.56 |
| 9 | 154 | 0.608 | 0.260 | 0.132 | 0.0370 | 5.27 | 4.60 |
| 10 | 154 | 0.577 | 0.237 | 0.186 | 0.0387 | 5.19 | 4.61 |
| 11 | 154 | 0.628 | 0.239 | 0.134 | 0.0301 | 5.28 | 4.62 |
| 12 | 154 | 0.621 | 0.235 | 0.145 | 0.0268 | 5.34 | 4.65 |
| 13 | 154 | 0.626 | 0.239 | 0.134 | 0.0241 | 5.37 | 4.73 |
| 14 | 154 | 0.638 | 0.225 | 0.137 | 0.0272 | 5.30 | 4.82 |
| 15 | 154 | 0.613 | 0.201 | 0.186 | 0.0314 | 5.29 | 4.98 |
| 16 | 154 | 0.686 | 0.162 | 0.152 | 0.0366 | 4.94 | 5.20 |
| 17 | 154 | 0.702 | 0.135 | 0.163 | 0.0266 | 5.21 | 5.22 |
| 18 | 154 | 0.707 | 0.123 | 0.169 | 0.0247 | 5.15 | 5.31 |
| 19 | 154 | 0.710 | 0.0987 | 0.191 | 0.0291 | 5.03 | 5.47 |
| 20 | 154 | 0.687 | 0.0827 | 0.230 | 0.0222 | 4.93 | 5.52 |
| 21 | 154 | 0.677 | 0.0593 | 0.264 | 0.0205 | 4.88 | 5.49 |
| 22 | 154 | 0.638 | 0.0528 | 0.309 | 0.0144 | 5.01 | 5.38 |
| 23 | 154 | 0.652 | 0.0505 | 0.298 | 0.0148 | 5.24 | 5.38 |
| 24 | 154 | 0.598 | 0.0410 | 0.361 | 0.0155 | 5.36 | 5.49 |
| 25 | 154 | 0.620 | 0.0461 | 0.333 | 0.0190 | 5.47 | 5.75 |
| 26 | 154 | 0.615 | 0.0435 | 0.342 | 0.0322 | 5.18 | 6.05 |
| 27 | 154 | 0.413 | 0.0199 | 0.567 | 0.0849 | 4.34 | 5.85 |

## h. Anomalies

- none flagged
