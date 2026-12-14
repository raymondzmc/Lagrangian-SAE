# Digest: il06-topk-distil-fresh-b1-lr1e-05-K1792-s0

## a. Header

- run: il06-topk-distil-fresh-b1-lr1e-05-K1792-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s0
- git commit: 0b856efe65
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction none
- change from the parent: no correction: top-k by |a| per token and layer with dropped neurons at zero, and every weight of the model trained on the KL from a frozen copy (the distillation stage of the Goodfire report's fine-tuning)
- config diff from the parent:
  - optim.fused: (absent) -> True
  - optim.lr: 0.0001 -> 1e-05
  - optim.matrix_optimizer: (absent) -> adam
  - optim.max_grad_norm: None -> 1.0
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - trainable.correction: recon_skip -> None
  - ... and 5 more keys

## b. Hypothesis and predictions

**Hypothesis**

M1 of the published baselines. A masked MLP has no linear path round its kept neurons, which the correction's bypass gives the other arms; training every weight has to route that through attention and the kept neurons.

**Predictions**

- starts as top-k alone with zero fill, far above top-k alone with mean fill
- ends above top-k + trained correction (0.4310) and above the method (0.3632)
- still improving at the last step (the rate does not decay)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.65% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.446 against train_kl_window_mean 0.450 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.448 | 0.434 [+3.2%] | - | 0.375 [+19.4%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.438 | 0.424 [+3.3%] | - | 0.371 [+17.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.438 | 0.424 [+3.3%] | - | 0.371 [+18.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1775 |
| trained numbers (count) | 751984000 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.438 nats
- step 5000: kept set never stops changing (final rate 0.324 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | output_share_from_bypass |
|---|---|---|---|---|---|
| 0 | 5.63 | - | 1790 | 1.00 | 0 |
| 10 | 4.90 | 4.93 | 1790 | 1.00 | 0 |
| 20 | 3.80 | 4.17 | 1790 | 1.00 | 0 |
| 40 | 2.52 | 2.79 | 1790 | 1.00 | 0 |
| 60 | 1.70 | 1.92 | 1790 | 1.00 | 0 |
| 120 | 0.987 | 1.04 | 1790 | 1.00 | 0 |
| 220 | 0.765 | 0.789 | 1790 | 1.00 | 0 |
| 420 | 0.681 | 0.674 | 1790 | 1.00 | 0 |
| 800 | 0.615 | 0.608 | 1790 | 1.00 | 0 |
| 1450 | 0.547 | 0.568 | 1790 | 1.00 | 0 |
| 2700 | 0.491 | 0.501 | 1790 | 1.00 | 0 |
| 5000 | 0.438 | 0.436 | 1790 | 1.00 | 0 |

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
