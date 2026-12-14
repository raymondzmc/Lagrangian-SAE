# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s1

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K7168-s1
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s1
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 1; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
- change from the parent: the correction gains the rank-1 term of Shabalin and Piotrowski's third form (our reading: per layer and sign, the sum of a trained p over the kept neurons of that sign, times a trained q)
- config diff from the parent:
  - optim.fused: (absent) -> False
  - optim.matrix_optimizer: (absent) -> adam
  - trainable.correction: recon_skip -> recon_skip_rank1
  - trainable.loss: (absent) -> kl
  - trainable.slice_gradients: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

M2 of the published baselines. The re-mixing matrix and the bypass already do most of what a term that reads only which neurons are kept can add, so the term changes little.

**Predictions**

- test KL within 2% of top-k + trained correction at this count and seed (0.2539 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.2252)

## c. Health flags

- reached the count: yes (active_count 7168 against K 7168, +0.0%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.41% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.246 against train_kl_window_mean 0.254 over the last 10% of steps (-2.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.253 | 0.256 [-1.0%] | - | 0.227 [+11.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.246 | 0.244 [+0.7%] | - | 0.217 [+13.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.246 | 0.244 [+0.7%] | - | 0.218 [+12.9%] |
| active_count, final step (neurons per token; nearer K is better) | 7168 | 7168 | - | 7115 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 350: spike: one training batch at 1.51 nats against a mean of 0.395 before it
- step 600: spike: one training batch at 1.69 nats against a mean of 0.469 before it
- step 1100: spike: one training batch at 1.49 nats against a mean of 0.396 before it
- step 1600: output_share_from_bypass at 90% of its final value
- step 1900: re-mixing matrix at 90% of its final change
- step 1900: bypass matrix at 90% of its final norm
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.241 nats
- step 5000: kept set never stops changing (final rate 0.176 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.769 | - | 7170 | 1.00 | 0 | 0 |
| 10 | 0.616 | 0.702 | 7170 | 1.00 | 0.141 | 0.00264 |
| 20 | 0.512 | 0.587 | 7170 | 1.00 | 0.329 | 0.00545 |
| 40 | 0.425 | 0.446 | 7170 | 1.00 | 0.736 | 0.00994 |
| 60 | 0.397 | 0.409 | 7170 | 1.00 | 1.17 | 0.0125 |
| 120 | 0.407 | 0.398 | 7170 | 1.00 | 2.91 | 0.0197 |
| 220 | 0.394 | 0.416 | 7170 | 1.00 | 4.91 | 0.0259 |
| 420 | 0.485 | 0.502 | 7170 | 1.00 | 8.07 | 0.0362 |
| 800 | 0.394 | 0.403 | 7170 | 1.00 | 11.3 | 0.0440 |
| 1450 | 0.386 | 0.417 | 7170 | 1.00 | 14.3 | 0.0515 |
| 2700 | 0.303 | 0.297 | 7170 | 1.00 | 16.7 | 0.0566 |
| 5000 | 0.246 | 0.257 | 7170 | 1.00 | 17.2 | 0.0577 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 256 | 0.469 | 0.356 | 0.175 | 0.0873 | 3.39 | 2.69 |
| 1 | 256 | 0.473 | 0.294 | 0.233 | 0.0750 | 3.23 | 2.59 |
| 2 | 256 | 0.509 | 0.269 | 0.223 | 0.0667 | 3.32 | 2.61 |
| 3 | 256 | 0.574 | 0.243 | 0.183 | 0.0589 | 3.35 | 2.74 |
| 4 | 256 | 0.623 | 0.243 | 0.134 | 0.0559 | 3.26 | 2.82 |
| 5 | 256 | 0.629 | 0.245 | 0.127 | 0.0486 | 3.29 | 2.79 |
| 6 | 256 | 0.674 | 0.234 | 0.0924 | 0.0394 | 3.43 | 2.88 |
| 7 | 256 | 0.666 | 0.221 | 0.113 | 0.0287 | 3.41 | 2.91 |
| 8 | 256 | 0.668 | 0.219 | 0.114 | 0.0250 | 3.44 | 2.90 |
| 9 | 256 | 0.660 | 0.198 | 0.142 | 0.0234 | 3.36 | 2.93 |
| 10 | 256 | 0.622 | 0.182 | 0.196 | 0.0256 | 3.23 | 2.94 |
| 11 | 256 | 0.688 | 0.176 | 0.136 | 0.0181 | 3.28 | 2.93 |
| 12 | 256 | 0.677 | 0.172 | 0.151 | 0.0177 | 3.29 | 2.94 |
| 13 | 256 | 0.686 | 0.175 | 0.139 | 0.0150 | 3.32 | 2.99 |
| 14 | 256 | 0.696 | 0.162 | 0.142 | 0.0158 | 3.27 | 3.03 |
| 15 | 256 | 0.663 | 0.147 | 0.190 | 0.0193 | 3.27 | 3.10 |
| 16 | 256 | 0.742 | 0.109 | 0.149 | 0.0211 | 3.11 | 3.19 |
| 17 | 256 | 0.734 | 0.0976 | 0.169 | 0.0157 | 3.27 | 3.24 |
| 18 | 256 | 0.743 | 0.0880 | 0.169 | 0.0136 | 3.30 | 3.27 |
| 19 | 256 | 0.744 | 0.0663 | 0.190 | 0.0162 | 3.15 | 3.33 |
| 20 | 256 | 0.710 | 0.0552 | 0.234 | 0.0126 | 3.08 | 3.35 |
| 21 | 256 | 0.690 | 0.0382 | 0.272 | 0.0106 | 3.06 | 3.31 |
| 22 | 256 | 0.648 | 0.0334 | 0.319 | 0.00798 | 3.16 | 3.26 |
| 23 | 256 | 0.669 | 0.0319 | 0.299 | 0.00889 | 3.27 | 3.26 |
| 24 | 256 | 0.614 | 0.0251 | 0.361 | 0.00832 | 3.31 | 3.28 |
| 25 | 256 | 0.643 | 0.0268 | 0.330 | 0.00962 | 3.35 | 3.38 |
| 26 | 256 | 0.643 | 0.0254 | 0.332 | 0.0164 | 3.17 | 3.47 |
| 27 | 256 | 0.422 | 0.0113 | 0.567 | 0.0326 | 2.48 | 3.30 |

## h. Anomalies

- none flagged
