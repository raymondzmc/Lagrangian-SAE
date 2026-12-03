# Digest: il06-topk-pub-recon-fresh-b1-K3584-s42

## a. Header

- run: il06-topk-pub-recon-fresh-b1-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon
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

- validation KL at K between 1.05 and 1.30 times the tuned baseline's (0.3339), i.e. 0.351 to 0.434; above the bypass form
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.385, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.63% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.364 against train_kl_window_mean 0.365 over the last 10% of steps (-0.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.366 | 0.334 [+9.7%] | - | 0.334 [+9.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.360 | 0.318 [+13.1%] | - | 0.318 [+13.1%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.360 | 0.318 [+13.1%] | - | 0.318 [+13.1%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 29388800 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4000: re-mixing matrix at 90% of its final change
- step 4100: best validation_kl on the probe batch: 0.355 nats
- step 5000: kept set never stops changing (final rate 0.247 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000562)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.97 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.95 | 2.85 | 3580 | 1.00 | 0.0148 | 0 |
| 20 | 2.90 | 2.86 | 3580 | 1.00 | 0.0544 | 0 |
| 40 | 2.67 | 2.57 | 3580 | 1.00 | 0.200 | 0 |
| 60 | 2.34 | 2.37 | 3580 | 1.00 | 0.426 | 0 |
| 120 | 1.52 | 1.51 | 3580 | 1.00 | 1.58 | 0 |
| 220 | 0.824 | 0.834 | 3580 | 1.00 | 4.66 | 0 |
| 420 | 0.571 | 0.573 | 3580 | 1.00 | 9.23 | 0 |
| 800 | 0.467 | 0.496 | 3580 | 1.00 | 14.4 | 0 |
| 1450 | 0.415 | 0.436 | 3580 | 1.00 | 20.5 | 0 |
| 2700 | 0.373 | 0.398 | 3580 | 1.00 | 28.5 | 0 |
| 5000 | 0.360 | 0.367 | 3580 | 1.00 | 38.0 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 128 | 0.942 | 0 | 0.0583 | 0.0637 | 7.52 |
| 1 | 128 | 0.913 | 0 | 0.0872 | 0.0465 | 7.50 |
| 2 | 128 | 0.906 | 0 | 0.0935 | 0.0603 | 5.80 |
| 3 | 128 | 0.928 | 0 | 0.0717 | 0.0588 | 7.36 |
| 4 | 128 | 0.930 | 0 | 0.0699 | 0.0500 | 7.28 |
| 5 | 128 | 0.941 | 0 | 0.0590 | 0.0408 | 7.51 |
| 6 | 128 | 0.942 | 0 | 0.0576 | 0.0390 | 7.42 |
| 7 | 128 | 0.936 | 0 | 0.0644 | 0.0297 | 7.37 |
| 8 | 128 | 0.935 | 0 | 0.0652 | 0.0227 | 7.58 |
| 9 | 128 | 0.909 | 0 | 0.0911 | 0.0202 | 7.77 |
| 10 | 128 | 0.912 | 0 | 0.0876 | 0.0194 | 7.71 |
| 11 | 128 | 0.934 | 0 | 0.0657 | 0.0169 | 7.97 |
| 12 | 128 | 0.903 | 0 | 0.0971 | 0.0158 | 8.20 |
| 13 | 128 | 0.927 | 0 | 0.0730 | 0.0131 | 8.10 |
| 14 | 128 | 0.930 | 0 | 0.0701 | 0.0134 | 7.86 |
| 15 | 128 | 0.936 | 0 | 0.0642 | 0.0151 | 8.01 |
| 16 | 128 | 0.968 | 0 | 0.0317 | 0.0235 | 7.58 |
| 17 | 128 | 0.969 | 0 | 0.0313 | 0.0144 | 7.27 |
| 18 | 128 | 0.969 | 0 | 0.0305 | 0.0161 | 7.18 |
| 19 | 128 | 0.980 | 0 | 0.0204 | 0.0226 | 7.10 |
| 20 | 128 | 0.984 | 0 | 0.0162 | 0.0174 | 6.73 |
| 21 | 128 | 0.994 | 0 | 0.00644 | 0.0148 | 6.37 |
| 22 | 128 | 0.995 | 0 | 0.00488 | 0.0123 | 6.14 |
| 23 | 128 | 0.995 | 0 | 0.00517 | 0.0111 | 6.09 |
| 24 | 128 | 0.997 | 0 | 0.00334 | 0.0126 | 6.10 |
| 25 | 128 | 0.997 | 0 | 0.00343 | 0.0173 | 6.20 |
| 26 | 128 | 0.997 | 0 | 0.00310 | 0.0242 | 6.44 |
| 27 | 128 | 0.999 | 0 | 0.000673 | 0.0133 | 6.20 |

## h. Anomalies

- none flagged
