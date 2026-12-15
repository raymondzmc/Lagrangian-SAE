# Digest: il17-topk-distil-fresh-b1-lr3e-06-K3584-s1

## a. Header

- run: il17-topk-distil-fresh-b1-lr3e-06-K3584-s1
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s1
- git commit: 9ad152ae29
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.clip: (absent) -> placement_free
  - optim.fused: (absent) -> True
  - optim.lr: 3e-05 -> 3e-06
  - optim.matrix_optimizer: (absent) -> adam
  - optim.max_grad_norm: None -> 1.0
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - ... and 7 more keys

## b. Hypothesis and predictions

**Hypothesis**

The published baselines carried from Qwen3-0.6B to Qwen3-1.7B: the same arm, built from this model's tuned top-k + trained correction run.

The run at 1e-5 collapsed (`il17-topk-distil-fresh-b1-lr1e-05-K3584-s1`): this is the brief's one rerun at 3e-6.

**Predictions**

- does not collapse; near this model's top-k + trained correction (Qwen3-0.6B: 7% above it at 32 a layer, 4% below at 256) and above the method

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.83% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.413 against train_kl_window_mean 0.438 over the last 10% of steps (-5.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.434 | 0.403 [+7.9%] | - | 0.352 [+23.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.412 | 0.386 [+6.6%] | - | 0.336 [+22.6%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.412 | 0.386 [+6.6%] | - | 0.333 [+23.6%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3490 |
| trained numbers (count) | 2032176512 | 234938368 | - | 235110400 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.405 nats
- step 5000: kept set never stops changing (final rate 0.310 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 3.62 | - | 3580 | 1.00 | 0 |
| 10 | 3.55 | 3.90 | 3580 | 1.00 | 0 |
| 20 | 3.30 | 3.52 | 3580 | 1.00 | 0 |
| 40 | 2.54 | 2.89 | 3580 | 1.00 | 0 |
| 60 | 1.88 | 2.25 | 3580 | 1.00 | 0 |
| 120 | 0.995 | 1.08 | 3580 | 1.00 | 0 |
| 220 | 0.704 | 0.749 | 3580 | 1.00 | 0 |
| 420 | 0.591 | 0.591 | 3580 | 1.00 | 0 |
| 800 | 0.511 | 0.550 | 3580 | 1.00 | 0 |
| 1450 | 0.485 | 0.507 | 3580 | 1.00 | 0 |
| 2700 | 0.439 | 0.460 | 3580 | 1.00 | 0 |
| 5000 | 0.412 | 0.437 | 3580 | 1.00 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset |
|---|---|---|---|---|
| 0 | 128 | 1.00 | 0 | 0 |
| 1 | 128 | 1.00 | 0 | 0 |
| 2 | 128 | 1.00 | 0 | 0 |
| 3 | 128 | 1.00 | 0 | 0 |
| 4 | 128 | 1.00 | 0 | 0 |
| 5 | 128 | 1.00 | 0 | 0 |
| 6 | 128 | 1.00 | 0 | 0 |
| 7 | 128 | 1.00 | 0 | 0 |
| 8 | 128 | 1.00 | 0 | 0 |
| 9 | 128 | 1.00 | 0 | 0 |
| 10 | 128 | 1.00 | 0 | 0 |
| 11 | 128 | 1.00 | 0 | 0 |
| 12 | 128 | 1.00 | 0 | 0 |
| 13 | 128 | 1.00 | 0 | 0 |
| 14 | 128 | 1.00 | 0 | 0 |
| 15 | 128 | 1.00 | 0 | 0 |
| 16 | 128 | 1.00 | 0 | 0 |
| 17 | 128 | 1.00 | 0 | 0 |
| 18 | 128 | 1.00 | 0 | 0 |
| 19 | 128 | 1.00 | 0 | 0 |
| 20 | 128 | 1.00 | 0 | 0 |
| 21 | 128 | 1.00 | 0 | 0 |
| 22 | 128 | 1.00 | 0 | 0 |
| 23 | 128 | 1.00 | 0 | 0 |
| 24 | 128 | 1.00 | 0 | 0 |
| 25 | 128 | 1.00 | 0 | 0 |
| 26 | 128 | 1.00 | 0 | 0 |
| 27 | 128 | 1.00 | 0 | 0 |

## h. Anomalies

- none flagged
