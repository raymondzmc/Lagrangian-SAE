# Digest: il17-topk-distil-fresh-b1-lr3e-06-K896-s1

## a. Header

- run: il17-topk-distil-fresh-b1-lr3e-06-K896-s1
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K896-s1
- git commit: 9ad152ae29
- model: Qwen/Qwen3-1.7B; K = 896 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.clip: (absent) -> placement_free
  - optim.fused: (absent) -> True
  - optim.lr: 0.0001 -> 3e-06
  - optim.matrix_optimizer: (absent) -> adam
  - optim.max_grad_norm: None -> 1.0
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - ... and 7 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

The run at 1e-5 is not collapsed by the rule (its last 250 updates are 1.02 times its best), but its validation KL rose from 0.793 at update 4,500 to 1.004 at the end and its last 20 updates show the same start as the collapsed runs. Rerun at 3e-6 outside the rule, and labelled so.

**Predictions**

- does not collapse; near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 896.0 against K 896.0, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.20% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.829 against train_kl_window_mean 0.853 over the last 10% of steps (-2.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.850 | 0.742 [+14.5%] | - | 0.638 [+33.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.809 | 0.704 [+14.9%] | - | 0.607 [+33.3%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.809 | 0.704 [+14.9%] | - | 0.616 [+31.3%] |
| active_count, final step (neurons per token; nearer K is better) | 896.0 | 896.0 | - | 853.4 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.809 nats
- step 5000: kept set never stops changing (final rate 0.355 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 8.62 | - | 896 | 1.00 | 0 |
| 10 | 9.52 | 7.52 | 896 | 1.00 | 0 |
| 20 | 8.19 | 7.71 | 896 | 1.00 | 0 |
| 40 | 5.79 | 6.10 | 896 | 1.00 | 0 |
| 60 | 5.38 | 5.47 | 896 | 1.00 | 0 |
| 120 | 3.38 | 3.28 | 896 | 1.00 | 0 |
| 220 | 1.71 | 1.83 | 896 | 1.00 | 0 |
| 420 | 1.24 | 1.24 | 896 | 1.00 | 0 |
| 800 | 1.08 | 1.12 | 896 | 1.00 | 0 |
| 1450 | 0.972 | 1.02 | 896 | 1.00 | 0 |
| 2700 | 0.862 | 0.916 | 896 | 1.00 | 0 |
| 5000 | 0.809 | 0.858 | 896 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 32.0 | 1.00 | 0 | 0 |
| 1 | 32.0 | 1.00 | 0 | 0 |
| 2 | 32.0 | 1.00 | 0 | 0 |
| 3 | 32.0 | 1.00 | 0 | 0 |
| 4 | 32.0 | 1.00 | 0 | 0 |
| 5 | 32.0 | 1.00 | 0 | 0 |
| 6 | 32.0 | 1.00 | 0 | 0 |
| 7 | 32.0 | 1.00 | 0 | 0 |
| 8 | 32.0 | 1.00 | 0 | 0 |
| 9 | 32.0 | 1.00 | 0 | 0 |
| 10 | 32.0 | 1.00 | 0 | 0 |
| 11 | 32.0 | 1.00 | 0 | 0 |
| 12 | 32.0 | 1.00 | 0 | 0 |
| 13 | 32.0 | 1.00 | 0 | 0 |
| 14 | 32.0 | 1.00 | 0 | 0 |
| 15 | 32.0 | 1.00 | 0 | 0 |
| 16 | 32.0 | 1.00 | 0 | 0 |
| 17 | 32.0 | 1.00 | 0 | 0 |
| 18 | 32.0 | 1.00 | 0 | 0 |
| 19 | 32.0 | 1.00 | 0 | 0 |
| 20 | 32.0 | 1.00 | 0 | 0 |
| 21 | 32.0 | 1.00 | 0 | 0 |
| 22 | 32.0 | 1.00 | 0 | 0 |
| 23 | 32.0 | 1.00 | 0 | 0 |
| 24 | 32.0 | 1.00 | 0 | 0 |
| 25 | 32.0 | 1.00 | 0 | 0 |
| 26 | 32.0 | 1.00 | 0 | 0 |
| 27 | 32.0 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
