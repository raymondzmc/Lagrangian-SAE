# Digest: il8-topk-distil-fresh-b1-lr1e-05-K9216-s42

## a. Header

- run: il8-topk-distil-fresh-b1-lr1e-05-K9216-s42
- parent: il8-topk-rcorr-fresh-b1-lr3e-05-clip10-K9216-s42
- git commit: 9ad152ae29
- model: Qwen/Qwen3-8B; K = 9216 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-8B: the same arm, built from this model's tuned top-k + trained correction run.

**Predictions**

- near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 9216 against K 9216, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.70% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.366 against train_kl_window_mean 0.420 over the last 10% of steps (-12.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.416 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.368 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.368 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 9216 | - | - | - |
| trained numbers (count) | 8191845760 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 420: spike: one training batch at 1.31 nats against a mean of 0.529 before it
- step 1450: spike: one training batch at 1.08 nats against a mean of 0.467 before it
- step 2950: spike: one training batch at 0.958 nats against a mean of 0.429 before it
- step 4300: best validation_kl on the probe batch: 0.359 nats
- step 5000: kept set never stops changing (final rate 0.345 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 4.48 | - | 9220 | 1.00 | 0 |
| 10 | 4.34 | 4.42 | 9220 | 1.00 | 0 |
| 20 | 3.72 | 4.21 | 9220 | 1.00 | 0 |
| 40 | 2.04 | 2.65 | 9220 | 1.00 | 0 |
| 60 | 1.22 | 1.56 | 9220 | 1.00 | 0 |
| 120 | 0.718 | 0.812 | 9220 | 1.00 | 0 |
| 220 | 0.545 | 0.639 | 9220 | 1.00 | 0 |
| 420 | 0.469 | 0.616 | 9220 | 1.00 | 0 |
| 800 | 0.435 | 0.491 | 9220 | 1.00 | 0 |
| 1450 | 0.407 | 0.469 | 9220 | 1.00 | 0 |
| 2700 | 0.394 | 0.429 | 9220 | 1.00 | 0 |
| 5000 | 0.368 | 0.421 | 9220 | 1.00 | 0 |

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
| 28 | 256 | 1.00 | 0 | 0 |
| 29 | 256 | 1.00 | 0 | 0 |
| 30 | 256 | 1.00 | 0 | 0 |
| 31 | 256 | 1.00 | 0 | 0 |
| 32 | 256 | 1.00 | 0 | 0 |
| 33 | 256 | 1.00 | 0 | 0 |
| 34 | 256 | 1.00 | 0 | 0 |
| 35 | 256 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
