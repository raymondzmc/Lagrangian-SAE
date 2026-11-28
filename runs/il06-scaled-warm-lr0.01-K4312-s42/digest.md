# Digest: il06-scaled-warm-lr0.01-K4312-s42

## a. Header

- run: il06-scaled-warm-lr0.01-K4312-s42
- parent: il06-topk-rcorr-warm-K4312-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: a trained scale per neuron inside each layer's top-k (log scale at rate 0.01), from the same start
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

Lead a of the brief: from the trained baseline a selection that contains top-k cannot be worse at step 0; does it get better than the baseline given the same extra steps?

**Predictions**

- at step 0 identical to il06-topk-rcorr-warm-K4312-s42 (0.294 on the probe batch)
- F true: at least 5% below il06-topk-rcorr-warm-K4312-s42 at exactly K
- F false: within 2% of it

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 6 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.31% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.320 against train_kl_window_mean 0.321 over the last 10% of steps (-0.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.327 | 0.315 [+4.0%] | 0.611 [-46.4%] | 0.297 [+10.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.320 | 0.299 [+6.7%] | 0.590 [-45.8%] | 0.289 [+10.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.320 | 0.299 [+6.7%] | 0.600 [-46.7%] | 0.289 [+10.6%] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | 4283 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 20: best validation_kl on the probe batch: 0.293 nats
- step 1150: output_share_from_bypass at 90% of its final value
- step 1500: re-mixing matrix at 90% of its final change
- step 1500: bypass matrix at 90% of its final norm
- step 1700: spike: one training batch at 1.76 nats against a mean of 0.379 before it
- step 3050: spike: one training batch at 1.11 nats against a mean of 0.342 before it
- step 3500: selection numbers at 90% of their final movement
- step 4200: spike: one training batch at 0.987 nats against a mean of 0.314 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: kept set never stops changing (final rate 0.164 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|
| 0 | 0.294 | - | 4310 | 0 | 1.00 | 17.6 | 0.0615 |
| 10 | 0.293 | 0.316 | 4310 | 0.00151 | 0.997 | 17.6 | 0.0616 |
| 20 | 0.293 | 0.303 | 4310 | 0.00395 | 0.992 | 17.6 | 0.0615 |
| 40 | 0.299 | 0.300 | 4310 | 0.0107 | 0.980 | 17.6 | 0.0616 |
| 60 | 0.310 | 0.322 | 4310 | 0.0200 | 0.965 | 17.6 | 0.0618 |
| 120 | 0.353 | 0.332 | 4310 | 0.0578 | 0.910 | 17.9 | 0.0624 |
| 220 | 0.383 | 0.347 | 4310 | 0.105 | 0.855 | 18.6 | 0.0646 |
| 420 | 0.442 | 0.385 | 4310 | 0.177 | 0.792 | 20.1 | 0.0682 |
| 800 | 0.409 | 0.388 | 4310 | 0.286 | 0.732 | 22.2 | 0.0735 |
| 1450 | 0.405 | 0.360 | 4310 | 0.444 | 0.684 | 24.5 | 0.0772 |
| 2700 | 0.377 | 0.349 | 4310 | 0.686 | 0.644 | 26.8 | 0.0826 |
| 5000 | 0.320 | 0.329 | 4310 | 0.871 | 0.625 | 27.4 | 0.0844 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.410 | 0.427 | 0.162 | 0.128 | 0.540 | 5.01 | 3.61 |
| 1 | 154 | 0.438 | 0.363 | 0.199 | 0.103 | 0.419 | 5.05 | 3.73 |
| 2 | 154 | 0.684 | 0.215 | 0.101 | 0.0924 | 0.478 | 5.23 | 3.91 |
| 3 | 154 | 0.523 | 0.316 | 0.161 | 0.0851 | 0.505 | 5.19 | 4.15 |
| 4 | 154 | 0.579 | 0.301 | 0.120 | 0.0794 | 0.559 | 5.05 | 4.29 |
| 5 | 154 | 0.572 | 0.309 | 0.119 | 0.0745 | 0.618 | 5.23 | 4.26 |
| 6 | 154 | 0.619 | 0.297 | 0.0841 | 0.0647 | 0.616 | 5.39 | 4.40 |
| 7 | 154 | 0.611 | 0.284 | 0.105 | 0.0487 | 0.609 | 5.43 | 4.43 |
| 8 | 154 | 0.609 | 0.284 | 0.107 | 0.0440 | 0.580 | 5.47 | 4.41 |
| 9 | 154 | 0.604 | 0.262 | 0.134 | 0.0385 | 0.591 | 5.20 | 4.45 |
| 10 | 154 | 0.572 | 0.240 | 0.189 | 0.0398 | 0.653 | 5.14 | 4.46 |
| 11 | 154 | 0.624 | 0.242 | 0.135 | 0.0328 | 0.710 | 5.22 | 4.46 |
| 12 | 154 | 0.616 | 0.239 | 0.145 | 0.0295 | 0.777 | 5.27 | 4.50 |
| 13 | 154 | 0.619 | 0.244 | 0.138 | 0.0258 | 0.754 | 5.33 | 4.58 |
| 14 | 154 | 0.634 | 0.227 | 0.139 | 0.0287 | 0.811 | 5.26 | 4.68 |
| 15 | 154 | 0.610 | 0.204 | 0.186 | 0.0338 | 0.911 | 5.25 | 4.84 |
| 16 | 154 | 0.682 | 0.163 | 0.155 | 0.0390 | 1.17 | 4.88 | 5.08 |
| 17 | 154 | 0.698 | 0.136 | 0.166 | 0.0275 | 1.04 | 5.19 | 5.13 |
| 18 | 154 | 0.703 | 0.124 | 0.173 | 0.0264 | 1.17 | 5.14 | 5.24 |
| 19 | 154 | 0.703 | 0.0990 | 0.198 | 0.0323 | 1.49 | 5.05 | 5.43 |
| 20 | 154 | 0.679 | 0.0829 | 0.238 | 0.0244 | 1.44 | 4.94 | 5.48 |
| 21 | 154 | 0.669 | 0.0600 | 0.271 | 0.0226 | 1.38 | 4.90 | 5.46 |
| 22 | 154 | 0.630 | 0.0530 | 0.317 | 0.0165 | 0.981 | 5.06 | 5.36 |
| 23 | 154 | 0.647 | 0.0506 | 0.302 | 0.0168 | 0.818 | 5.29 | 5.37 |
| 24 | 154 | 0.592 | 0.0413 | 0.367 | 0.0171 | 0.890 | 5.41 | 5.49 |
| 25 | 154 | 0.614 | 0.0465 | 0.340 | 0.0205 | 1.17 | 5.52 | 5.76 |
| 26 | 154 | 0.605 | 0.0441 | 0.351 | 0.0360 | 1.63 | 5.21 | 6.07 |
| 27 | 154 | 0.399 | 0.0195 | 0.581 | 0.0877 | 1.08 | 4.29 | 5.84 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.501
- validation_kl ends +9.1% above its best (step 20)
