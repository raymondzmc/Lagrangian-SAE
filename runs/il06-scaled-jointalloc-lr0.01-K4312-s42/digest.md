# Digest: il06-scaled-jointalloc-lr0.01-K4312-s42

## a. Header

- run: il06-scaled-jointalloc-lr0.01-K4312-s42
- parent: il06-topk-jointalloc-rcorr-K4312-s42
- git commit: f3d3213e79
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: a trained scale per neuron inside each layer's top-k (log scale at rate 0.01), under the same split of K across layers
- config diff from the parent:
  - optim.lr: 0.0001 -> 0.01
  - trainable.correction_lr: None -> 0.0001
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.kind: topk_layer -> topk_scaled
  - trainable.mask.score: magnitude -> (absent)
  - trainable.mask.seed: 0 -> (absent)
  - trainable.train: correction -> both

## b. Hypothesis and predictions

**Hypothesis**

F with the half of C that held: the joint run's split gave 2.3%; if learned scales give more on top, the two add.

**Predictions**

- at step 0 it is il06-topk-jointalloc-rcorr-K4312-s42
- F true: below that run (0.302) by the same margin il06-scaled-lr0.01-K4312-s42 is below the baseline, so below the joint arm's 0.297
- F false: within 2% of 0.302

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.57% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.313 against train_kl_window_mean 0.328 over the last 10% of steps (-4.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.324 | 0.309 [+4.8%] | 0.611 [-46.9%] | 0.297 [+9.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.310 | 0.294 [+5.5%] | 0.590 [-47.4%] | 0.289 [+7.5%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.310 | 0.294 [+5.5%] | 0.600 [-48.2%] | 0.289 [+7.4%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1000: spike: one training batch at 1.30 nats against a mean of 0.446 before it
- step 1200: spike: one training batch at 1.74 nats against a mean of 0.498 before it
- step 1600: output_share_from_bypass at 90% of its final value
- step 2000: re-mixing matrix at 90% of its final change
- step 2000: bypass matrix at 90% of its final norm
- step 2650: spike: one training batch at 1.23 nats against a mean of 0.389 before it
- step 3550: selection numbers at 90% of their final movement
- step 4850: best validation_kl on the probe batch: 0.309 nats
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.178 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 1.27 | - | 4310 | 0 | 0.724 | 0 | 0 |
| 10 | 0.924 | 1.15 | 4310 | 0.00171 | 0.724 | 0.150 | 0.00300 |
| 20 | 0.751 | 0.833 | 4310 | 0.00442 | 0.724 | 0.367 | 0.00666 |
| 40 | 0.575 | 0.636 | 4310 | 0.0107 | 0.723 | 0.782 | 0.0115 |
| 60 | 0.528 | 0.588 | 4310 | 0.0183 | 0.722 | 1.21 | 0.0142 |
| 120 | 0.499 | 0.505 | 4310 | 0.0485 | 0.718 | 2.81 | 0.0209 |
| 220 | 0.463 | 0.478 | 4310 | 0.0881 | 0.709 | 4.70 | 0.0265 |
| 420 | 0.504 | 0.473 | 4310 | 0.153 | 0.687 | 7.80 | 0.0371 |
| 800 | 0.429 | 0.457 | 4310 | 0.247 | 0.661 | 10.6 | 0.0431 |
| 1450 | 0.453 | 0.438 | 4310 | 0.393 | 0.624 | 14.1 | 0.0525 |
| 2700 | 0.385 | 0.402 | 4310 | 0.609 | 0.591 | 16.8 | 0.0585 |
| 5000 | 0.310 | 0.334 | 4310 | 0.777 | 0.573 | 17.5 | 0.0598 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 160 | 0.453 | 0.362 | 0.184 | 0.107 | 0.552 | 3.35 | 2.65 |
| 1 | 91.0 | 0.436 | 0.310 | 0.254 | 0.0854 | 0.435 | 3.24 | 2.59 |
| 2 | 88.0 | 0.475 | 0.312 | 0.213 | 0.0808 | 0.502 | 3.22 | 2.70 |
| 3 | 81.0 | 0.539 | 0.262 | 0.199 | 0.0795 | 0.474 | 3.29 | 2.80 |
| 4 | 86.0 | 0.599 | 0.259 | 0.142 | 0.0724 | 0.527 | 3.29 | 2.84 |
| 5 | 100 | 0.602 | 0.258 | 0.140 | 0.0611 | 0.570 | 3.30 | 2.81 |
| 6 | 106 | 0.656 | 0.247 | 0.0975 | 0.0560 | 0.570 | 3.43 | 2.88 |
| 7 | 90.0 | 0.648 | 0.232 | 0.121 | 0.0395 | 0.560 | 3.41 | 2.90 |
| 8 | 86.0 | 0.644 | 0.232 | 0.124 | 0.0328 | 0.526 | 3.47 | 2.89 |
| 9 | 99.0 | 0.635 | 0.209 | 0.156 | 0.0323 | 0.555 | 3.30 | 2.90 |
| 10 | 124 | 0.596 | 0.191 | 0.214 | 0.0330 | 0.627 | 3.21 | 2.94 |
| 11 | 131 | 0.657 | 0.192 | 0.151 | 0.0273 | 0.677 | 3.29 | 2.95 |
| 12 | 130 | 0.653 | 0.186 | 0.161 | 0.0251 | 0.734 | 3.29 | 2.97 |
| 13 | 116 | 0.654 | 0.192 | 0.154 | 0.0221 | 0.709 | 3.32 | 3.02 |
| 14 | 139 | 0.672 | 0.177 | 0.151 | 0.0228 | 0.739 | 3.28 | 3.06 |
| 15 | 152 | 0.644 | 0.160 | 0.195 | 0.0262 | 0.858 | 3.25 | 3.12 |
| 16 | 264 | 0.745 | 0.109 | 0.146 | 0.0234 | 0.990 | 3.13 | 3.17 |
| 17 | 176 | 0.723 | 0.102 | 0.175 | 0.0204 | 0.959 | 3.35 | 3.24 |
| 18 | 213 | 0.735 | 0.0911 | 0.174 | 0.0176 | 1.01 | 3.36 | 3.33 |
| 19 | 271 | 0.738 | 0.0667 | 0.195 | 0.0174 | 1.13 | 3.29 | 3.39 |
| 20 | 242 | 0.705 | 0.0556 | 0.239 | 0.0152 | 1.12 | 3.26 | 3.44 |
| 21 | 229 | 0.681 | 0.0396 | 0.279 | 0.0133 | 1.04 | 3.23 | 3.46 |
| 22 | 176 | 0.635 | 0.0360 | 0.329 | 0.0120 | 0.908 | 3.36 | 3.43 |
| 23 | 157 | 0.652 | 0.0345 | 0.314 | 0.0131 | 0.839 | 3.48 | 3.44 |
| 24 | 164 | 0.602 | 0.0268 | 0.371 | 0.0127 | 0.930 | 3.53 | 3.49 |
| 25 | 199 | 0.633 | 0.0282 | 0.338 | 0.0153 | 1.04 | 3.56 | 3.59 |
| 26 | 266 | 0.635 | 0.0270 | 0.338 | 0.0194 | 1.18 | 3.36 | 3.68 |
| 27 | 176 | 0.420 | 0.0117 | 0.569 | 0.0358 | 0.981 | 2.65 | 3.51 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.504
