# Digest: il06-topk-pub-recon-fresh-b1-K1792-s42

## a. Header

- run: il06-topk-pub-recon-fresh-b1-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon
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

- validation KL at K between 1.05 and 1.30 times the tuned baseline's (0.4304), i.e. 0.452 to 0.560; above the bypass form
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.469, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.72% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.497 against train_kl_window_mean 0.496 over the last 10% of steps (+0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.497 | 0.430 [+15.5%] | - | 0.430 [+15.5%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.489 | 0.422 [+15.7%] | - | 0.422 [+15.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.489 | 0.422 [+15.7%] | - | 0.422 [+15.7%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 29388800 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4050: re-mixing matrix at 90% of its final change
- step 5000: best validation_kl on the probe batch: 0.489 nats
- step 5000: kept set never stops changing (final rate 0.266 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000559)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.63 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.57 | 5.10 | 1790 | 1.00 | 0.0135 | 0 |
| 20 | 5.29 | 4.97 | 1790 | 1.00 | 0.0525 | 0 |
| 40 | 4.89 | 4.67 | 1790 | 1.00 | 0.196 | 0 |
| 60 | 4.44 | 4.26 | 1790 | 1.00 | 0.421 | 0 |
| 120 | 2.76 | 2.68 | 1790 | 1.00 | 1.45 | 0 |
| 220 | 1.45 | 1.44 | 1790 | 1.00 | 4.42 | 0 |
| 420 | 0.872 | 0.874 | 1790 | 1.00 | 9.31 | 0 |
| 800 | 0.693 | 0.716 | 1790 | 1.00 | 15.1 | 0 |
| 1450 | 0.611 | 0.612 | 1790 | 1.00 | 21.9 | 0 |
| 2700 | 0.538 | 0.548 | 1790 | 1.00 | 31.1 | 0 |
| 5000 | 0.489 | 0.500 | 1790 | 1.00 | 42.4 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.935 | 0 | 0.0649 | 0.0753 | 8.19 |
| 1 | 64.0 | 0.892 | 0 | 0.108 | 0.0586 | 8.21 |
| 2 | 64.0 | 0.873 | 0 | 0.127 | 0.0769 | 5.64 |
| 3 | 64.0 | 0.906 | 0 | 0.0942 | 0.0694 | 7.98 |
| 4 | 64.0 | 0.921 | 0 | 0.0787 | 0.0589 | 7.87 |
| 5 | 64.0 | 0.928 | 0 | 0.0715 | 0.0532 | 8.16 |
| 6 | 64.0 | 0.935 | 0 | 0.0654 | 0.0488 | 8.06 |
| 7 | 64.0 | 0.924 | 0 | 0.0759 | 0.0374 | 7.95 |
| 8 | 64.0 | 0.927 | 0 | 0.0734 | 0.0283 | 8.22 |
| 9 | 64.0 | 0.903 | 0 | 0.0969 | 0.0251 | 8.33 |
| 10 | 64.0 | 0.907 | 0 | 0.0931 | 0.0258 | 8.29 |
| 11 | 64.0 | 0.925 | 0 | 0.0752 | 0.0230 | 8.60 |
| 12 | 64.0 | 0.885 | 0 | 0.115 | 0.0219 | 8.83 |
| 13 | 64.0 | 0.910 | 0 | 0.0904 | 0.0177 | 8.80 |
| 14 | 64.0 | 0.914 | 0 | 0.0856 | 0.0184 | 8.66 |
| 15 | 64.0 | 0.921 | 0 | 0.0792 | 0.0204 | 8.88 |
| 16 | 64.0 | 0.960 | 0 | 0.0404 | 0.0359 | 8.55 |
| 17 | 64.0 | 0.965 | 0 | 0.0355 | 0.0212 | 8.23 |
| 18 | 64.0 | 0.965 | 0 | 0.0346 | 0.0244 | 8.19 |
| 19 | 64.0 | 0.975 | 0 | 0.0245 | 0.0368 | 8.26 |
| 20 | 64.0 | 0.981 | 0 | 0.0193 | 0.0298 | 7.87 |
| 21 | 64.0 | 0.992 | 0 | 0.00846 | 0.0267 | 7.58 |
| 22 | 64.0 | 0.994 | 0 | 0.00598 | 0.0223 | 7.22 |
| 23 | 64.0 | 0.994 | 0 | 0.00613 | 0.0202 | 7.16 |
| 24 | 64.0 | 0.996 | 0 | 0.00417 | 0.0211 | 7.18 |
| 25 | 64.0 | 0.996 | 0 | 0.00412 | 0.0296 | 7.38 |
| 26 | 64.0 | 0.995 | 0 | 0.00499 | 0.0416 | 7.82 |
| 27 | 64.0 | 0.999 | 0 | 0.000926 | 0.0331 | 7.24 |

## h. Anomalies

- none flagged
