# Digest: il06-topk-pub-reconskip-fresh-b1-K3584-s42

## a. Header

- run: il06-topk-pub-reconskip-fresh-b1-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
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

- validation KL at K between 1.00 and 1.15 times the tuned baseline's (0.3339), i.e. 0.334 to 0.384; the bypass form below the form without it
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.385, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.70% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.327 against train_kl_window_mean 0.337 over the last 10% of steps (-3.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.340 | 0.334 [+1.9%] | - | 0.334 [+1.9%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.333 | 0.318 [+4.8%] | - | 0.318 [+4.8%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.333 | 0.318 [+4.8%] | - | 0.318 [+4.8%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 58748928 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2400: spike: one training batch at 1.02 nats against a mean of 0.373 before it
- step 3150: output_share_from_bypass at 90% of its final value
- step 3300: spike: one training batch at 1.32 nats against a mean of 0.352 before it
- step 3850: re-mixing matrix at 90% of its final change
- step 3950: bypass matrix at 90% of its final norm
- step 4850: best validation_kl on the probe batch: 0.322 nats
- step 5000: kept set never stops changing (final rate 0.364 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000794)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.97 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 2.87 | 2.83 | 3580 | 1.00 | 0.0148 | 0.000116 |
| 20 | 2.68 | 2.74 | 3580 | 1.00 | 0.0544 | 0.000439 |
| 40 | 2.13 | 2.15 | 3580 | 1.00 | 0.202 | 0.00167 |
| 60 | 1.58 | 1.67 | 3580 | 1.00 | 0.443 | 0.00358 |
| 120 | 0.763 | 0.803 | 3580 | 1.00 | 1.66 | 0.0115 |
| 220 | 0.536 | 0.535 | 3580 | 1.00 | 4.52 | 0.0306 |
| 420 | 0.484 | 0.467 | 3580 | 1.00 | 8.48 | 0.0595 |
| 800 | 0.404 | 0.435 | 3580 | 1.00 | 12.8 | 0.0813 |
| 1450 | 0.383 | 0.394 | 3580 | 1.00 | 17.5 | 0.0952 |
| 2700 | 0.344 | 0.366 | 3580 | 1.00 | 23.3 | 0.111 |
| 5000 | 0.333 | 0.340 | 3580 | 1.00 | 29.9 | 0.128 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.629 | 0.361 | 0.00957 | 0.0809 | 5.63 | 3.23 |
| 1 | 128 | 0.616 | 0.375 | 0.00903 | 0.0499 | 5.61 | 3.34 |
| 2 | 128 | 0.612 | 0.378 | 0.00975 | 0.0521 | 4.17 | 4.07 |
| 3 | 128 | 0.640 | 0.352 | 0.00826 | 0.0375 | 5.31 | 5.03 |
| 4 | 128 | 0.661 | 0.331 | 0.00731 | 0.0298 | 5.22 | 5.65 |
| 5 | 128 | 0.641 | 0.353 | 0.00649 | 0.0280 | 5.29 | 6.07 |
| 6 | 128 | 0.647 | 0.347 | 0.00583 | 0.0216 | 5.27 | 6.60 |
| 7 | 128 | 0.652 | 0.342 | 0.00577 | 0.0174 | 5.34 | 6.62 |
| 8 | 128 | 0.644 | 0.350 | 0.00565 | 0.0154 | 5.25 | 6.74 |
| 9 | 128 | 0.646 | 0.347 | 0.00765 | 0.0125 | 5.38 | 7.19 |
| 10 | 128 | 0.647 | 0.343 | 0.00915 | 0.0120 | 5.61 | 6.79 |
| 11 | 128 | 0.665 | 0.329 | 0.00587 | 0.0108 | 5.89 | 7.69 |
| 12 | 128 | 0.646 | 0.347 | 0.00704 | 0.0117 | 6.24 | 7.85 |
| 13 | 128 | 0.660 | 0.334 | 0.00641 | 0.00947 | 6.18 | 7.56 |
| 14 | 128 | 0.680 | 0.314 | 0.00632 | 0.0101 | 6.14 | 7.13 |
| 15 | 128 | 0.682 | 0.310 | 0.00763 | 0.0112 | 6.36 | 7.60 |
| 16 | 128 | 0.746 | 0.248 | 0.00544 | 0.0176 | 6.25 | 7.76 |
| 17 | 128 | 0.789 | 0.206 | 0.00579 | 0.0117 | 5.87 | 7.11 |
| 18 | 128 | 0.791 | 0.203 | 0.00604 | 0.0129 | 5.82 | 7.39 |
| 19 | 128 | 0.820 | 0.175 | 0.00497 | 0.0187 | 5.97 | 7.74 |
| 20 | 128 | 0.842 | 0.153 | 0.00472 | 0.0145 | 5.67 | 7.49 |
| 21 | 128 | 0.901 | 0.0968 | 0.00265 | 0.0134 | 5.53 | 7.26 |
| 22 | 128 | 0.915 | 0.0827 | 0.00210 | 0.0106 | 5.40 | 7.18 |
| 23 | 128 | 0.918 | 0.0799 | 0.00214 | 0.0102 | 5.43 | 7.18 |
| 24 | 128 | 0.936 | 0.0628 | 0.00159 | 0.0110 | 5.53 | 7.27 |
| 25 | 128 | 0.935 | 0.0635 | 0.00159 | 0.0159 | 5.69 | 7.47 |
| 26 | 128 | 0.934 | 0.0640 | 0.00165 | 0.0226 | 6.03 | 8.14 |
| 27 | 128 | 0.977 | 0.0221 | 0.000416 | 0.0124 | 5.86 | 7.07 |

## h. Anomalies

- layer 0 alone costs 0.0809 nats, 5.58 times the median layer
