# Digest: il17-topk-pub-reconskip-fresh-b1-K3584-s42

## a. Header

- run: il17-topk-pub-reconskip-fresh-b1-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: top-k + trained correction as Shabalin and Piotrowski publish it (appendix A.1) in place of our tuned re-implementation: top-k by |activation| with dropped neurons at zero (ours: from the mean, at the mean); the correction y R + x S + b; loss = mean per-layer FVU + KL weighted at every step to the FVU's size (ours: KL only); Muon for the matrices, Adam for the biases, rate 1e-4, 200 warm-up steps, no decay (ours: Adam, 3e-5, 100 warm-up steps, cosine to 0.1)
- config diff from the parent:
  - optim.lr: 3e-05 -> 0.0001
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

- validation KL at K between 1.00 and 1.15 times the tuned baseline's (0.4049), i.e. 0.405 to 0.466; the bypass form below the form without it
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.324, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -5.75% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.475 against train_kl_window_mean 0.495 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.493 | 0.405 [+21.7%] | - | 0.405 [+21.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.467 | 0.380 [+23.0%] | - | 0.380 [+23.0%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.467 | 0.380 [+23.0%] | - | 0.380 [+23.0%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 234938368 | 234938368 | - | 234938368 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 3200: best validation_kl on the probe batch: 0.448 nats
- step 3500: output_share_from_bypass at 90% of its final value
- step 3800: re-mixing matrix at 90% of its final change
- step 4050: bypass matrix at 90% of its final norm
- step 4100: spike: one training batch at 1.03 nats against a mean of 0.491 before it
- step 5000: kept set never stops changing (final rate 0.406 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.00104)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.64 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 3.50 | 3.73 | 3580 | 1.00 | 0.0292 | 5.08e-05 |
| 20 | 3.29 | 3.58 | 3580 | 1.00 | 0.110 | 0.000188 |
| 40 | 2.48 | 2.97 | 3580 | 1.00 | 0.409 | 0.000681 |
| 60 | 1.71 | 2.07 | 3580 | 1.00 | 0.863 | 0.00141 |
| 120 | 0.803 | 0.877 | 3580 | 1.00 | 3.15 | 0.00430 |
| 220 | 0.570 | 0.641 | 3580 | 1.00 | 8.98 | 0.0117 |
| 420 | 0.572 | 0.604 | 3580 | 1.00 | 16.9 | 0.0216 |
| 800 | 0.564 | 0.581 | 3580 | 1.00 | 25.5 | 0.0291 |
| 1450 | 0.490 | 0.556 | 3580 | 1.00 | 34.8 | 0.0356 |
| 2700 | 0.488 | 0.519 | 3580 | 1.00 | 46.1 | 0.0418 |
| 5000 | 0.467 | 0.489 | 3580 | 1.00 | 58.6 | 0.0507 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.615 | 0.379 | 0.00559 | 0.0790 | 10.9 | 7.84 |
| 1 | 128 | 0.607 | 0.385 | 0.00723 | 0.0376 | 10.9 | 7.69 |
| 2 | 128 | 0.641 | 0.353 | 0.00550 | 0.0651 | 7.19 | 9.29 |
| 3 | 128 | 0.649 | 0.346 | 0.00578 | 0.0541 | 11.0 | 10.7 |
| 4 | 128 | 0.676 | 0.319 | 0.00467 | 0.0427 | 10.9 | 12.5 |
| 5 | 128 | 0.680 | 0.316 | 0.00438 | 0.0356 | 11.2 | 13.4 |
| 6 | 128 | 0.688 | 0.308 | 0.00432 | 0.0319 | 11.2 | 14.5 |
| 7 | 128 | 0.688 | 0.308 | 0.00412 | 0.0235 | 11.3 | 15.1 |
| 8 | 128 | 0.698 | 0.298 | 0.00388 | 0.0210 | 11.1 | 15.2 |
| 9 | 128 | 0.720 | 0.276 | 0.00397 | 0.0194 | 11.3 | 15.5 |
| 10 | 128 | 0.726 | 0.270 | 0.00410 | 0.0194 | 11.4 | 14.5 |
| 11 | 128 | 0.759 | 0.238 | 0.00284 | 0.0182 | 11.5 | 15.3 |
| 12 | 128 | 0.753 | 0.244 | 0.00291 | 0.0172 | 11.5 | 15.5 |
| 13 | 128 | 0.760 | 0.237 | 0.00282 | 0.0134 | 11.4 | 15.2 |
| 14 | 128 | 0.784 | 0.213 | 0.00265 | 0.0140 | 11.4 | 14.8 |
| 15 | 128 | 0.797 | 0.200 | 0.00293 | 0.0145 | 11.5 | 15.2 |
| 16 | 128 | 0.874 | 0.124 | 0.00198 | 0.0237 | 11.9 | 14.6 |
| 17 | 128 | 0.890 | 0.108 | 0.00204 | 0.0136 | 11.4 | 13.9 |
| 18 | 128 | 0.899 | 0.0986 | 0.00199 | 0.0136 | 11.3 | 13.9 |
| 19 | 128 | 0.939 | 0.0598 | 0.00114 | 0.0205 | 11.2 | 13.7 |
| 20 | 128 | 0.958 | 0.0416 | 0.000803 | 0.0160 | 11.1 | 13.4 |
| 21 | 128 | 0.969 | 0.0303 | 0.000573 | 0.0141 | 11.1 | 13.1 |
| 22 | 128 | 0.975 | 0.0246 | 0.000409 | 0.0126 | 10.9 | 13.0 |
| 23 | 128 | 0.976 | 0.0240 | 0.000433 | 0.0102 | 10.9 | 12.9 |
| 24 | 128 | 0.980 | 0.0196 | 0.000348 | 0.0136 | 11.0 | 13.2 |
| 25 | 128 | 0.976 | 0.0232 | 0.000472 | 0.0204 | 11.3 | 13.6 |
| 26 | 128 | 0.984 | 0.0158 | 0.000296 | 0.0260 | 11.5 | 13.9 |
| 27 | 128 | 0.996 | 0.00432 | 5.02e-05 | 0.0250 | 10.4 | 12.8 |

## h. Anomalies

- none flagged
