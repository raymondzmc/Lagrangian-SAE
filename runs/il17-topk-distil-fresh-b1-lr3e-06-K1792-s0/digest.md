# Digest: il17-topk-distil-fresh-b1-lr3e-06-K1792-s0

## a. Header

- run: il17-topk-distil-fresh-b1-lr3e-06-K1792-s0
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 9ad152ae29
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

The run at 1e-5 collapsed (`il17-topk-distil-fresh-b1-lr1e-05-K1792-s0`): this is the brief's one rerun at 3e-6.

**Predictions**

- does not collapse; near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.62% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.583 against train_kl_window_mean 0.616 over the last 10% of steps (-5.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.618 | - | - | 0.474 [+30.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.597 | - | - | 0.443 [+34.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.597 | - | - | 0.454 [+31.5%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | - | - | 1754 |
| trained numbers (count) | 2032176512 | - | - | 235110400 |
| training steps (count) | 5000 | - | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4550: best validation_kl on the probe batch: 0.571 nats
- step 5000: kept set never stops changing (final rate 0.341 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 |
| 10 | 5.54 | 5.62 | 1790 | 1.00 | 0 |
| 20 | 5.20 | 5.30 | 1790 | 1.00 | 0 |
| 40 | 4.43 | 4.57 | 1790 | 1.00 | 0 |
| 60 | 3.66 | 3.88 | 1790 | 1.00 | 0 |
| 120 | 1.68 | 1.98 | 1790 | 1.00 | 0 |
| 220 | 1.05 | 1.21 | 1790 | 1.00 | 0 |
| 420 | 0.844 | 0.919 | 1790 | 1.00 | 0 |
| 800 | 0.745 | 0.819 | 1790 | 1.00 | 0 |
| 1450 | 0.697 | 0.747 | 1790 | 1.00 | 0 |
| 2700 | 0.624 | 0.651 | 1790 | 1.00 | 0 |
| 5000 | 0.597 | 0.615 | 1790 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 64.0 | 1.00 | 0 | 0 |
| 1 | 64.0 | 1.00 | 0 | 0 |
| 2 | 64.0 | 1.00 | 0 | 0 |
| 3 | 64.0 | 1.00 | 0 | 0 |
| 4 | 64.0 | 1.00 | 0 | 0 |
| 5 | 64.0 | 1.00 | 0 | 0 |
| 6 | 64.0 | 1.00 | 0 | 0 |
| 7 | 64.0 | 1.00 | 0 | 0 |
| 8 | 64.0 | 1.00 | 0 | 0 |
| 9 | 64.0 | 1.00 | 0 | 0 |
| 10 | 64.0 | 1.00 | 0 | 0 |
| 11 | 64.0 | 1.00 | 0 | 0 |
| 12 | 64.0 | 1.00 | 0 | 0 |
| 13 | 64.0 | 1.00 | 0 | 0 |
| 14 | 64.0 | 1.00 | 0 | 0 |
| 15 | 64.0 | 1.00 | 0 | 0 |
| 16 | 64.0 | 1.00 | 0 | 0 |
| 17 | 64.0 | 1.00 | 0 | 0 |
| 18 | 64.0 | 1.00 | 0 | 0 |
| 19 | 64.0 | 1.00 | 0 | 0 |
| 20 | 64.0 | 1.00 | 0 | 0 |
| 21 | 64.0 | 1.00 | 0 | 0 |
| 22 | 64.0 | 1.00 | 0 | 0 |
| 23 | 64.0 | 1.00 | 0 | 0 |
| 24 | 64.0 | 1.00 | 0 | 0 |
| 25 | 64.0 | 1.00 | 0 | 0 |
| 26 | 64.0 | 1.00 | 0 | 0 |
| 27 | 64.0 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
