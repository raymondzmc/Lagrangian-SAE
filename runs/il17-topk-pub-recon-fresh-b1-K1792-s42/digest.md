# Digest: il17-topk-pub-recon-fresh-b1-K1792-s42

## a. Header

- run: il17-topk-pub-recon-fresh-b1-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: top-k + trained correction as Shabalin and Piotrowski publish it (appendix A.1) in place of our tuned re-implementation: top-k by |activation| with dropped neurons at zero (ours: from the mean, at the mean); the correction y R + b (no bypass); loss = mean per-layer FVU + KL weighted at every step to the FVU's size (ours: KL only); Muon for the matrices, Adam for the biases, rate 1e-4, 200 warm-up steps, no decay (ours: Adam, 1e-4, 100 warm-up steps, cosine to 0.1)
- config diff from the parent:
  - optim.matrix_optimizer: (absent) -> muon
  - optim.min_lr_factor: 0.1 -> 1.0
  - optim.warmup_steps: 100 -> 200
  - trainable.correction: recon_skip -> recon
  - trainable.loss: (absent) -> fvu_plus_matched_kl
  - trainable.mask.score: magnitude -> absolute
  - trainable.off_value: mean -> zero

## b. Hypothesis and predictions

**Hypothesis**

The published recipe trains part of its correction for reconstruction rather than for the model's output, and drops neurons to zero rather than to their mean; both should cost KL at a fixed count. Muon and the absence of decay are unknowns. So the published version is expected to be no better than our tuned baseline on validation KL, and the comparator stays our tuned top-k.

**Predictions**

- validation KL at K between 1.05 and 1.30 times the tuned baseline's (0.5480), i.e. 0.575 to 0.712; above the bypass form
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.468, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.94% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.558 against train_kl_window_mean 0.593 over the last 10% of steps (-6.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.591 | 0.548 [+7.9%] | - | 0.548 [+7.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.567 | 0.510 [+11.1%] | - | 0.510 [+11.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.567 | 0.510 [+11.1%] | - | 0.510 [+11.1%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 117497856 | 234938368 | - | 234938368 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3950: re-mixing matrix at 90% of its final change
- step 4550: best validation_kl on the probe batch: 0.547 nats
- step 5000: kept set never stops changing (final rate 0.323 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000752)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.47 | 5.45 | 1790 | 1.00 | 0.0258 | 0 |
| 20 | 5.27 | 5.28 | 1790 | 1.00 | 0.104 | 0 |
| 40 | 4.97 | 4.94 | 1790 | 1.00 | 0.405 | 0 |
| 60 | 4.48 | 4.45 | 1790 | 1.00 | 0.899 | 0 |
| 120 | 2.84 | 2.98 | 1790 | 1.00 | 2.90 | 0 |
| 220 | 1.34 | 1.48 | 1790 | 1.00 | 8.25 | 0 |
| 420 | 0.839 | 0.964 | 1790 | 1.00 | 16.8 | 0 |
| 800 | 0.729 | 0.769 | 1790 | 1.00 | 26.3 | 0 |
| 1450 | 0.628 | 0.694 | 1790 | 1.00 | 36.9 | 0 |
| 2700 | 0.566 | 0.633 | 1790 | 1.00 | 50.6 | 0 |
| 5000 | 0.567 | 0.587 | 1790 | 1.00 | 67.1 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.943 | 0 | 0.0573 | 0.0685 | 13.1 |
| 1 | 64.0 | 0.920 | 0 | 0.0802 | 0.0478 | 13.3 |
| 2 | 64.0 | 0.933 | 0 | 0.0675 | 0.0760 | 7.50 |
| 3 | 64.0 | 0.940 | 0 | 0.0603 | 0.0663 | 13.1 |
| 4 | 64.0 | 0.954 | 0 | 0.0463 | 0.0663 | 13.0 |
| 5 | 64.0 | 0.962 | 0 | 0.0383 | 0.0564 | 13.2 |
| 6 | 64.0 | 0.968 | 0 | 0.0315 | 0.0496 | 13.2 |
| 7 | 64.0 | 0.969 | 0 | 0.0313 | 0.0431 | 13.2 |
| 8 | 64.0 | 0.972 | 0 | 0.0284 | 0.0360 | 13.3 |
| 9 | 64.0 | 0.973 | 0 | 0.0269 | 0.0330 | 13.3 |
| 10 | 64.0 | 0.967 | 0 | 0.0326 | 0.0326 | 13.4 |
| 11 | 64.0 | 0.978 | 0 | 0.0219 | 0.0281 | 13.3 |
| 12 | 64.0 | 0.975 | 0 | 0.0252 | 0.0276 | 13.3 |
| 13 | 64.0 | 0.978 | 0 | 0.0221 | 0.0213 | 13.3 |
| 14 | 64.0 | 0.979 | 0 | 0.0205 | 0.0207 | 13.2 |
| 15 | 64.0 | 0.982 | 0 | 0.0179 | 0.0225 | 13.3 |
| 16 | 64.0 | 0.992 | 0 | 0.00792 | 0.0414 | 13.2 |
| 17 | 64.0 | 0.993 | 0 | 0.00659 | 0.0209 | 12.8 |
| 18 | 64.0 | 0.993 | 0 | 0.00692 | 0.0230 | 12.7 |
| 19 | 64.0 | 0.997 | 0 | 0.00302 | 0.0302 | 12.6 |
| 20 | 64.0 | 0.998 | 0 | 0.00188 | 0.0244 | 12.2 |
| 21 | 64.0 | 0.999 | 0 | 0.00133 | 0.0243 | 12.2 |
| 22 | 64.0 | 0.999 | 0 | 0.00103 | 0.0230 | 12.0 |
| 23 | 64.0 | 0.999 | 0 | 0.00101 | 0.0175 | 11.9 |
| 24 | 64.0 | 0.999 | 0 | 0.000781 | 0.0235 | 12.1 |
| 25 | 64.0 | 0.999 | 0 | 0.00102 | 0.0316 | 12.4 |
| 26 | 64.0 | 0.999 | 0 | 0.000529 | 0.0414 | 12.5 |
| 27 | 64.0 | 1.000 | 0 | 0.000114 | 0.0490 | 10.9 |

## h. Anomalies

- none flagged
