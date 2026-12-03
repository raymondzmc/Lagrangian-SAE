# Digest: il17-topk-pub-recon-fresh-b1-K3584-s42

## a. Header

- run: il17-topk-pub-recon-fresh-b1-K3584-s42
- parent: il17-topk-rcorr-fresh-b1-lr3e-05-K3584-s42
- git commit: 4954fb7aa4
- model: Qwen/Qwen3-1.7B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon
- change from the parent: top-k + trained correction as Shabalin and Piotrowski publish it (appendix A.1) in place of our tuned re-implementation: top-k by |activation| with dropped neurons at zero (ours: from the mean, at the mean); the correction y R + b (no bypass); loss = mean per-layer FVU + KL weighted at every step to the FVU's size (ours: KL only); Muon for the matrices, Adam for the biases, rate 1e-4, 200 warm-up steps, no decay (ours: Adam, 3e-5, 100 warm-up steps, cosine to 0.1)
- config diff from the parent:
  - optim.lr: 3e-05 -> 0.0001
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

- validation KL at K between 1.05 and 1.30 times the tuned baseline's (0.4049), i.e. 0.425 to 0.526; above the bypass form
- mean per-layer FVU (single layer replaced, the unmodified input) below the tuned baseline's (0.324, report's behaviour table), as the loss now asks for it
- the KL weight (FVU / KL) settles within the first 500 steps and the training KL still falls over the last 10% of steps (under-trained, as every arm)
- Muon trains: the training loss falls by more than half of its first value within 1,000 steps

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.02% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.444 against train_kl_window_mean 0.454 over the last 10% of steps (-2.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.452 | 0.405 [+11.7%] | - | 0.405 [+11.7%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.438 | 0.380 [+15.2%] | - | 0.380 [+15.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.438 | 0.380 [+15.2%] | - | 0.380 [+15.2%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3584 |
| trained numbers (count) | 117497856 | 234938368 | - | 234938368 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2950: best validation_kl on the probe batch: 0.431 nats
- step 3900: re-mixing matrix at 90% of its final change
- step 5000: kept set never stops changing (final rate 0.288 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000756)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.64 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 3.59 | 3.73 | 3580 | 1.00 | 0.0291 | 0 |
| 20 | 3.53 | 3.69 | 3580 | 1.00 | 0.108 | 0 |
| 40 | 3.02 | 3.43 | 3580 | 1.00 | 0.401 | 0 |
| 60 | 2.55 | 2.95 | 3580 | 1.00 | 0.856 | 0 |
| 120 | 1.39 | 1.60 | 3580 | 1.00 | 2.91 | 0 |
| 220 | 0.774 | 0.859 | 3580 | 1.00 | 8.75 | 0 |
| 420 | 0.584 | 0.630 | 3580 | 1.00 | 17.0 | 0 |
| 800 | 0.499 | 0.541 | 3580 | 1.00 | 26.2 | 0 |
| 1450 | 0.465 | 0.506 | 3580 | 1.00 | 36.4 | 0 |
| 2700 | 0.441 | 0.471 | 3580 | 1.00 | 49.3 | 0 |
| 5000 | 0.438 | 0.450 | 3580 | 1.00 | 64.5 | 0 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start |
|---|---|---|---|---|---|---|
| 0 | 128 | 0.949 | 0 | 0.0510 | 0.0511 | 12.7 |
| 1 | 128 | 0.938 | 0 | 0.0623 | 0.0440 | 12.9 |
| 2 | 128 | 0.945 | 0 | 0.0546 | 0.0613 | 8.17 |
| 3 | 128 | 0.955 | 0 | 0.0446 | 0.0544 | 12.8 |
| 4 | 128 | 0.959 | 0 | 0.0408 | 0.0506 | 12.7 |
| 5 | 128 | 0.967 | 0 | 0.0333 | 0.0501 | 12.9 |
| 6 | 128 | 0.974 | 0 | 0.0261 | 0.0470 | 12.9 |
| 7 | 128 | 0.971 | 0 | 0.0287 | 0.0401 | 12.9 |
| 8 | 128 | 0.974 | 0 | 0.0258 | 0.0314 | 12.9 |
| 9 | 128 | 0.973 | 0 | 0.0268 | 0.0267 | 13.0 |
| 10 | 128 | 0.969 | 0 | 0.0310 | 0.0259 | 13.0 |
| 11 | 128 | 0.980 | 0 | 0.0202 | 0.0226 | 12.9 |
| 12 | 128 | 0.977 | 0 | 0.0232 | 0.0217 | 12.9 |
| 13 | 128 | 0.979 | 0 | 0.0206 | 0.0157 | 12.8 |
| 14 | 128 | 0.982 | 0 | 0.0177 | 0.0156 | 12.6 |
| 15 | 128 | 0.983 | 0 | 0.0167 | 0.0168 | 12.7 |
| 16 | 128 | 0.993 | 0 | 0.00674 | 0.0275 | 12.6 |
| 17 | 128 | 0.994 | 0 | 0.00635 | 0.0147 | 12.2 |
| 18 | 128 | 0.994 | 0 | 0.00631 | 0.0151 | 12.0 |
| 19 | 128 | 0.997 | 0 | 0.00250 | 0.0208 | 11.8 |
| 20 | 128 | 0.999 | 0 | 0.00146 | 0.0175 | 11.5 |
| 21 | 128 | 0.999 | 0 | 0.000897 | 0.0154 | 11.5 |
| 22 | 128 | 0.999 | 0 | 0.000656 | 0.0146 | 11.3 |
| 23 | 128 | 0.999 | 0 | 0.000677 | 0.0107 | 11.3 |
| 24 | 128 | 0.999 | 0 | 0.000547 | 0.0136 | 11.4 |
| 25 | 128 | 0.999 | 0 | 0.000711 | 0.0211 | 11.6 |
| 26 | 128 | 1.000 | 0 | 0.000414 | 0.0268 | 11.7 |
| 27 | 128 | 1.000 | 0 | 7.55e-05 | 0.0258 | 10.7 |

## h. Anomalies

- none flagged
