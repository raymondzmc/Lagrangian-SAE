# Digest: il17-topk-distil-fresh-b1-lr1e-05-K7168-s1

## a. Header

- run: il17-topk-distil-fresh-b1-lr1e-05-K7168-s1
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K7168-s1
- git commit: 31a71a3417
- model: Qwen/Qwen3-1.7B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.clip: (absent) -> placement_free
  - optim.fused: (absent) -> True
  - optim.lr: 3e-05 -> 1e-05
  - optim.matrix_optimizer: (absent) -> adam
  - optim.max_grad_norm: None -> 1.0
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - ... and 7 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.23% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.321 against train_kl_window_mean 0.325 over the last 10% of steps (-1.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.324 | 0.297 [+9.2%] | - | 0.259 [+25.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.321 | 0.299 [+7.3%] | - | 0.256 [+25.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.321 | 0.299 [+7.3%] | - | 0.246 [+30.4%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7057 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 950: spike: one training batch at 0.816 nats against a mean of 0.375 before it
- step 2000: spike: one training batch at 0.780 nats against a mean of 0.339 before it
- step 3300: spike: one training batch at 0.684 nats against a mean of 0.330 before it
- step 3350: best validation_kl on the probe batch: 0.313 nats
- step 5000: kept set never stops changing (final rate 0.365 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 2.03 | - | 7170 | 1.00 | 0 |
| 10 | 1.82 | 2.25 | 7170 | 1.00 | 0 |
| 20 | 1.49 | 1.83 | 7170 | 1.00 | 0 |
| 40 | 0.910 | 1.16 | 7170 | 1.00 | 0 |
| 60 | 0.681 | 0.774 | 7170 | 1.00 | 0 |
| 120 | 0.476 | 0.505 | 7170 | 1.00 | 0 |
| 220 | 0.433 | 0.440 | 7170 | 1.00 | 0 |
| 420 | 0.366 | 0.379 | 7170 | 1.00 | 0 |
| 800 | 0.357 | 0.370 | 7170 | 1.00 | 0 |
| 1450 | 0.341 | 0.354 | 7170 | 1.00 | 0 |
| 2700 | 0.328 | 0.332 | 7170 | 1.00 | 0 |
| 5000 | 0.321 | 0.326 | 7170 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 256 | 1.00 | 0 | 0 |
| 1 | 256 | 1.00 | 0 | 0 |
| 2 | 256 | 1.00 | 0 | 0 |
| 3 | 256 | 1.00 | 0 | 0 |
| 4 | 256 | 1.00 | 0 | 0 |
| 5 | 256 | 1.00 | 0 | 0 |
| 6 | 256 | 1.00 | 0 | 0 |
| 7 | 256 | 1.00 | 0 | 0 |
| 8 | 256 | 1.00 | 0 | 0 |
| 9 | 256 | 1.00 | 0 | 0 |
| 10 | 256 | 1.00 | 0 | 0 |
| 11 | 256 | 1.00 | 0 | 0 |
| 12 | 256 | 1.00 | 0 | 0 |
| 13 | 256 | 1.00 | 0 | 0 |
| 14 | 256 | 1.00 | 0 | 0 |
| 15 | 256 | 1.00 | 0 | 0 |
| 16 | 256 | 1.00 | 0 | 0 |
| 17 | 256 | 1.00 | 0 | 0 |
| 18 | 256 | 1.00 | 0 | 0 |
| 19 | 256 | 1.00 | 0 | 0 |
| 20 | 256 | 1.00 | 0 | 0 |
| 21 | 256 | 1.00 | 0 | 0 |
| 22 | 256 | 1.00 | 0 | 0 |
| 23 | 256 | 1.00 | 0 | 0 |
| 24 | 256 | 1.00 | 0 | 0 |
| 25 | 256 | 1.00 | 0 | 0 |
| 26 | 256 | 1.00 | 0 | 0 |
| 27 | 256 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
