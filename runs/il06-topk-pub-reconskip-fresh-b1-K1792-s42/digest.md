# Digest: il06-topk-pub-reconskip-fresh-b1-K1792-s42

## a. Header

- run: il06-topk-pub-reconskip-fresh-b1-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: top-k + trained correction as Shabalin and Piotrowski publish it (appendix A.1) in place of our tuned re-implementation: top-k by |activation| with dropped neurons at zero (ours: from the mean, at the mean); the correction y R + x S + b; loss = mean per-layer FVU + KL weighted at every step to the FVU's size (ours: KL only); Muon for the matrices, Adam for the biases, rate 1e-4, 200 warm-up steps, no decay (ours: Adam, 1e-4, 100 warm-up steps, cosine to 0.1)
- config diff from the parent:
  - optim.matrix_optimizer: (absent) -> muon
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - trainable.loss: (absent) -> fvu_plus_matched_kl
  - trainable.mask.score: magnitude -> absolute
  - trainable.off_value: mean -> zero

## b. Hypothesis and predictions

**Hypothesis**

The published recipe trains part of its correction for reconstruction rather than for the model's output, and drops neurons to zero rather than to their mean; both should cost KL at a fixed count. Muon and the absence of decay are unknowns. So the published version is expected to be no better than our tuned baseline on validation KL, and the comparator stays our tuned top-k.

**Predictions**

- validation KL at K between 1.00 and 1.15 times the tuned baseline's (0.4304), i.e. 0.430 to 0.495; the bypass form below the form without it
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.469, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -7.20% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.420 against train_kl_window_mean 0.426 over the last 10% of steps (-1.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.428 | 0.430 [-0.6%] | - | 0.430 [-0.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.415 | 0.422 [-1.8%] | - | 0.422 [-1.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.415 | 0.422 [-1.8%] | - | 0.422 [-1.8%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2400: spike: one training batch at 1.13 nats against a mean of 0.476 before it
- step 3300: output_share_from_bypass at 90% of its final value
- step 3950: re-mixing matrix at 90% of its final change
- step 4050: bypass matrix at 90% of its final norm
- step 4850: best validation_kl on the probe batch: 0.407 nats
- step 5000: kept set never stops changing (final rate 0.389 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000785)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.63 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.28 | 5.04 | 1790 | 1.00 | 0.0137 | 0.000120 |
| 20 | 4.86 | 4.76 | 1790 | 1.00 | 0.0533 | 0.000455 |
| 40 | 3.66 | 3.69 | 1790 | 1.00 | 0.198 | 0.00166 |
| 60 | 2.81 | 2.91 | 1790 | 1.00 | 0.417 | 0.00363 |
| 120 | 1.25 | 1.32 | 1790 | 1.00 | 1.55 | 0.0123 |
| 220 | 0.764 | 0.754 | 1790 | 1.00 | 4.50 | 0.0338 |
| 420 | 0.632 | 0.623 | 1790 | 1.00 | 8.64 | 0.0680 |
| 800 | 0.542 | 0.568 | 1790 | 1.00 | 13.3 | 0.0967 |
| 1450 | 0.501 | 0.514 | 1790 | 1.00 | 18.5 | 0.115 |
| 2700 | 0.443 | 0.466 | 1790 | 1.00 | 25.2 | 0.136 |
| 5000 | 0.415 | 0.431 | 1790 | 1.00 | 33.2 | 0.158 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.595 | 0.396 | 0.00942 | 0.0841 | 5.87 | 3.40 |
| 1 | 64.0 | 0.574 | 0.417 | 0.00859 | 0.0426 | 5.71 | 3.61 |
| 2 | 64.0 | 0.570 | 0.418 | 0.0114 | 0.0622 | 3.77 | 4.41 |
| 3 | 64.0 | 0.605 | 0.386 | 0.00898 | 0.0402 | 5.43 | 5.45 |
| 4 | 64.0 | 0.633 | 0.360 | 0.00723 | 0.0338 | 5.36 | 6.16 |
| 5 | 64.0 | 0.606 | 0.387 | 0.00696 | 0.0332 | 5.52 | 6.58 |
| 6 | 64.0 | 0.613 | 0.381 | 0.00592 | 0.0267 | 5.48 | 7.20 |
| 7 | 64.0 | 0.624 | 0.371 | 0.00572 | 0.0197 | 5.58 | 7.17 |
| 8 | 64.0 | 0.611 | 0.383 | 0.00594 | 0.0179 | 5.49 | 7.28 |
| 9 | 64.0 | 0.615 | 0.377 | 0.00754 | 0.0143 | 5.70 | 7.68 |
| 10 | 64.0 | 0.605 | 0.386 | 0.00856 | 0.0159 | 6.11 | 7.44 |
| 11 | 64.0 | 0.616 | 0.378 | 0.00598 | 0.0147 | 6.44 | 8.57 |
| 12 | 64.0 | 0.588 | 0.405 | 0.00738 | 0.0150 | 6.89 | 9.03 |
| 13 | 64.0 | 0.602 | 0.391 | 0.00696 | 0.0126 | 6.88 | 8.62 |
| 14 | 64.0 | 0.617 | 0.376 | 0.00678 | 0.0123 | 6.86 | 8.28 |
| 15 | 64.0 | 0.618 | 0.373 | 0.00831 | 0.0143 | 7.09 | 8.90 |
| 16 | 64.0 | 0.665 | 0.329 | 0.00587 | 0.0240 | 7.03 | 9.54 |
| 17 | 64.0 | 0.750 | 0.244 | 0.00603 | 0.0162 | 6.63 | 8.24 |
| 18 | 64.0 | 0.749 | 0.245 | 0.00611 | 0.0191 | 6.65 | 8.76 |
| 19 | 64.0 | 0.772 | 0.222 | 0.00538 | 0.0294 | 6.92 | 9.37 |
| 20 | 64.0 | 0.797 | 0.198 | 0.00508 | 0.0241 | 6.57 | 8.94 |
| 21 | 64.0 | 0.860 | 0.136 | 0.00331 | 0.0225 | 6.49 | 8.70 |
| 22 | 64.0 | 0.889 | 0.108 | 0.00254 | 0.0189 | 6.25 | 8.32 |
| 23 | 64.0 | 0.895 | 0.102 | 0.00250 | 0.0185 | 6.28 | 8.21 |
| 24 | 64.0 | 0.915 | 0.0833 | 0.00200 | 0.0195 | 6.44 | 8.52 |
| 25 | 64.0 | 0.914 | 0.0843 | 0.00200 | 0.0281 | 6.71 | 9.16 |
| 26 | 64.0 | 0.898 | 0.0993 | 0.00265 | 0.0386 | 7.27 | 10.3 |
| 27 | 64.0 | 0.972 | 0.0279 | 0.000547 | 0.0306 | 6.80 | 8.55 |

## h. Anomalies

- none flagged
