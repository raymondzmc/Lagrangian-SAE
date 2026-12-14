# Digest: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s42

## a. Header

- run: il06-topk-rcorr-rank1-fresh-b1-lr0.0001-K3584-s42
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: f0138d2ba8
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip_rank1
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

- test KL within 2% of top-k + trained correction at this count and seed (0.3317 on the three-seed mean)
- the rank-1 output vectors stay small beside the offset: the term carries under 5% of what the layer writes
- the method stays lower (three-seed mean 0.2856)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.49% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.321 against train_kl_window_mean 0.328 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.330 | 0.334 [-1.2%] | - | 0.284 [+16.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.317 | 0.318 [-0.4%] | - | 0.273 [+16.2%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.317 | 0.318 [-0.4%] | - | 0.273 [+16.2%] |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | 3581 |
| trained numbers (count) | 58978304 | 58748928 | - | 58834944 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 390: spike: one training batch at 1.29 nats against a mean of 0.488 before it
- step 700: spike: one training batch at 1.23 nats against a mean of 0.491 before it
- step 850: spike: one training batch at 1.45 nats against a mean of 0.508 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2200: bypass matrix at 90% of its final norm
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.317 nats
- step 5000: kept set never stops changing (final rate 0.199 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.83 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.31 | 1.25 | 3580 | 1.00 | 0.167 | 0.00337 |
| 20 | 0.876 | 1.03 | 3580 | 1.00 | 0.399 | 0.00753 |
| 40 | 0.676 | 0.724 | 3580 | 1.00 | 0.837 | 0.0130 |
| 60 | 0.605 | 0.628 | 3580 | 1.00 | 1.24 | 0.0156 |
| 120 | 0.548 | 0.559 | 3580 | 1.00 | 2.78 | 0.0220 |
| 220 | 0.508 | 0.517 | 3580 | 1.00 | 4.63 | 0.0283 |
| 420 | 0.599 | 0.591 | 3580 | 1.00 | 7.64 | 0.0389 |
| 800 | 0.470 | 0.508 | 3580 | 1.00 | 10.7 | 0.0449 |
| 1450 | 0.433 | 0.456 | 3580 | 1.00 | 14.0 | 0.0524 |
| 2700 | 0.387 | 0.403 | 3580 | 1.00 | 16.9 | 0.0599 |
| 5000 | 0.317 | 0.328 | 3580 | 1.00 | 17.7 | 0.0626 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.472 | 0.338 | 0.190 | 0.0936 | 2.99 | 2.31 |
| 1 | 128 | 0.452 | 0.297 | 0.251 | 0.0739 | 3.13 | 2.45 |
| 2 | 128 | 0.486 | 0.289 | 0.225 | 0.0710 | 3.24 | 2.56 |
| 3 | 128 | 0.553 | 0.251 | 0.196 | 0.0627 | 3.28 | 2.65 |
| 4 | 128 | 0.608 | 0.253 | 0.139 | 0.0609 | 3.23 | 2.72 |
| 5 | 128 | 0.614 | 0.251 | 0.136 | 0.0548 | 3.27 | 2.69 |
| 6 | 128 | 0.663 | 0.239 | 0.0976 | 0.0467 | 3.40 | 2.77 |
| 7 | 128 | 0.654 | 0.225 | 0.121 | 0.0345 | 3.38 | 2.79 |
| 8 | 128 | 0.653 | 0.226 | 0.121 | 0.0299 | 3.45 | 2.78 |
| 9 | 128 | 0.643 | 0.207 | 0.150 | 0.0268 | 3.30 | 2.81 |
| 10 | 128 | 0.596 | 0.191 | 0.213 | 0.0292 | 3.22 | 2.87 |
| 11 | 128 | 0.659 | 0.192 | 0.149 | 0.0233 | 3.29 | 2.88 |
| 12 | 128 | 0.652 | 0.186 | 0.162 | 0.0217 | 3.31 | 2.90 |
| 13 | 128 | 0.661 | 0.187 | 0.153 | 0.0182 | 3.34 | 2.96 |
| 14 | 128 | 0.672 | 0.174 | 0.154 | 0.0195 | 3.31 | 3.01 |
| 15 | 128 | 0.638 | 0.159 | 0.203 | 0.0240 | 3.29 | 3.10 |
| 16 | 128 | 0.714 | 0.121 | 0.164 | 0.0313 | 3.16 | 3.24 |
| 17 | 128 | 0.714 | 0.104 | 0.182 | 0.0210 | 3.39 | 3.28 |
| 18 | 128 | 0.717 | 0.0976 | 0.186 | 0.0217 | 3.42 | 3.41 |
| 19 | 128 | 0.716 | 0.0760 | 0.208 | 0.0278 | 3.35 | 3.55 |
| 20 | 128 | 0.684 | 0.0634 | 0.253 | 0.0205 | 3.38 | 3.62 |
| 21 | 128 | 0.667 | 0.0457 | 0.287 | 0.0183 | 3.36 | 3.64 |
| 22 | 128 | 0.630 | 0.0401 | 0.330 | 0.0132 | 3.49 | 3.60 |
| 23 | 128 | 0.650 | 0.0379 | 0.312 | 0.0132 | 3.64 | 3.61 |
| 24 | 128 | 0.595 | 0.0302 | 0.375 | 0.0140 | 3.69 | 3.68 |
| 25 | 128 | 0.610 | 0.0323 | 0.358 | 0.0186 | 3.75 | 3.83 |
| 26 | 128 | 0.617 | 0.0296 | 0.354 | 0.0285 | 3.56 | 3.97 |
| 27 | 128 | 0.432 | 0.0121 | 0.556 | 0.0346 | 2.71 | 3.77 |

## h. Anomalies

- none flagged
