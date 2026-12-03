# Digest: il17-topk-pub-reconskip-fresh-b1-K1792-s42

## a. Header

- run: il17-topk-pub-reconskip-fresh-b1-K1792-s42
- parent: il17-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-1.7B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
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

- validation KL at K between 1.00 and 1.15 times the tuned baseline's (0.5480), i.e. 0.548 to 0.630; the bypass form below the form without it
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.468, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +2.01% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.555 against train_kl_window_mean 0.607 over the last 10% of steps (-8.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.603 | 0.548 [+10.0%] | - | 0.548 [+10.0%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.559 | 0.510 [+9.5%] | - | 0.510 [+9.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.559 | 0.510 [+9.5%] | - | 0.510 [+9.5%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 234938368 | 234938368 | - | 234938368 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1500: spike: one training batch at 2.08 nats against a mean of 0.701 before it
- step 2450: spike: one training batch at 1.90 nats against a mean of 0.650 before it
- step 3600: output_share_from_bypass at 90% of its final value
- step 3850: re-mixing matrix at 90% of its final change
- step 4100: bypass matrix at 90% of its final norm
- step 4650: best validation_kl on the probe batch: 0.534 nats
- step 5000: kept set never stops changing (final rate 0.429 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.00103)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.51 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 5.54 | 5.39 | 1790 | 1.00 | 0.0270 | 5.72e-05 |
| 20 | 5.19 | 5.20 | 1790 | 1.00 | 0.108 | 0.000214 |
| 40 | 4.41 | 4.58 | 1790 | 1.00 | 0.415 | 0.000768 |
| 60 | 3.39 | 3.60 | 1790 | 1.00 | 0.924 | 0.00161 |
| 120 | 1.37 | 1.53 | 1790 | 1.00 | 2.93 | 0.00486 |
| 220 | 0.843 | 0.910 | 1790 | 1.00 | 8.77 | 0.0131 |
| 420 | 0.709 | 0.810 | 1790 | 1.00 | 16.8 | 0.0256 |
| 800 | 0.682 | 0.741 | 1790 | 1.00 | 25.6 | 0.0358 |
| 1450 | 0.647 | 0.701 | 1790 | 1.00 | 35.2 | 0.0442 |
| 2700 | 0.573 | 0.644 | 1790 | 1.00 | 47.2 | 0.0520 |
| 5000 | 0.559 | 0.597 | 1790 | 1.00 | 60.8 | 0.0635 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.591 | 0.399 | 0.00910 | 0.0831 | 11.0 | 7.81 |
| 1 | 64.0 | 0.568 | 0.426 | 0.00688 | 0.0445 | 11.0 | 7.88 |
| 2 | 64.0 | 0.617 | 0.377 | 0.00564 | 0.0715 | 6.27 | 9.62 |
| 3 | 64.0 | 0.624 | 0.370 | 0.00598 | 0.0580 | 11.0 | 11.1 |
| 4 | 64.0 | 0.664 | 0.331 | 0.00449 | 0.0422 | 10.9 | 13.1 |
| 5 | 64.0 | 0.669 | 0.326 | 0.00439 | 0.0378 | 11.3 | 13.8 |
| 6 | 64.0 | 0.673 | 0.323 | 0.00441 | 0.0349 | 11.4 | 15.0 |
| 7 | 64.0 | 0.677 | 0.320 | 0.00395 | 0.0273 | 11.5 | 15.7 |
| 8 | 64.0 | 0.681 | 0.315 | 0.00407 | 0.0258 | 11.4 | 15.6 |
| 9 | 64.0 | 0.705 | 0.291 | 0.00389 | 0.0250 | 11.6 | 15.8 |
| 10 | 64.0 | 0.699 | 0.297 | 0.00392 | 0.0263 | 11.8 | 15.2 |
| 11 | 64.0 | 0.731 | 0.266 | 0.00285 | 0.0235 | 11.8 | 16.2 |
| 12 | 64.0 | 0.723 | 0.274 | 0.00289 | 0.0208 | 11.9 | 16.7 |
| 13 | 64.0 | 0.727 | 0.270 | 0.00282 | 0.0171 | 11.9 | 16.5 |
| 14 | 64.0 | 0.750 | 0.247 | 0.00262 | 0.0177 | 11.9 | 16.1 |
| 15 | 64.0 | 0.765 | 0.232 | 0.00280 | 0.0190 | 12.1 | 16.6 |
| 16 | 64.0 | 0.843 | 0.155 | 0.00205 | 0.0346 | 12.4 | 16.1 |
| 17 | 64.0 | 0.872 | 0.126 | 0.00199 | 0.0187 | 12.0 | 15.0 |
| 18 | 64.0 | 0.880 | 0.118 | 0.00201 | 0.0203 | 11.9 | 15.1 |
| 19 | 64.0 | 0.921 | 0.0775 | 0.00125 | 0.0294 | 11.9 | 14.9 |
| 20 | 64.0 | 0.942 | 0.0569 | 0.000942 | 0.0241 | 11.7 | 14.4 |
| 21 | 64.0 | 0.954 | 0.0455 | 0.000769 | 0.0223 | 11.7 | 14.2 |
| 22 | 64.0 | 0.963 | 0.0362 | 0.000610 | 0.0200 | 11.6 | 14.0 |
| 23 | 64.0 | 0.965 | 0.0344 | 0.000633 | 0.0171 | 11.5 | 14.0 |
| 24 | 64.0 | 0.970 | 0.0296 | 0.000490 | 0.0230 | 11.7 | 14.3 |
| 25 | 64.0 | 0.959 | 0.0408 | 0.000675 | 0.0300 | 12.1 | 15.0 |
| 26 | 64.0 | 0.976 | 0.0241 | 0.000392 | 0.0402 | 12.3 | 15.5 |
| 27 | 64.0 | 0.994 | 0.00548 | 7.90e-05 | 0.0504 | 10.6 | 13.9 |

## h. Anomalies

- none flagged
