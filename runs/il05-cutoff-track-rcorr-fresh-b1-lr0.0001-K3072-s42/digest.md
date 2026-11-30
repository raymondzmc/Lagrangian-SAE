# Digest: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K3072-s42

## a. Header

- run: il05-cutoff-track-rcorr-fresh-b1-lr0.0001-K3072-s42
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K3584-s42
- git commit: b991c48afc
- model: Qwen/Qwen2.5-0.5B; K = 3072 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: Qwen2.5-0.5B (24 layers of 4,864 neurons) in place of Qwen3-0.6B; 128 neurons a layer is 2.63% of a layer; every arm's correction at 1e-4, not tuned on this model
- config diff from the parent:
  - eval.matched.target_l0: 3584.0 -> 3072.0
  - model.name: Qwen/Qwen3-0.6B -> Qwen/Qwen2.5-0.5B
  - trainable.mask.initial_active: 3584.0 -> 3072.0

## b. Hypothesis and predictions

**Hypothesis**

The three arms on the Qwen model that MIB scores, trained as on Qwen3-0.6B on general text, so that each mask can be read as a ranking of MLP neurons on MIB's IOI and MCQA tasks. No tuning; the KL comparison on this model is a by-product and is reported with that caveat.

**Predictions**

- the order of the three arms on KL is the one seen on both Qwen3 models: the frozen form lowest, then the cut-off, then top-k
- the count ends within 1% of K for the two mask arms
- under-trained

## c. Health flags

- reached the count: yes (active_count 3098 against K 3072, +0.8%)
- NaN or spike: yes (0 non-finite values, 7 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.26% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.474 against train_kl_window_mean 0.492 over the last 10% of steps (-3.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.496 | 0.518 [-4.2%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.470 | 0.504 [-6.8%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.467 | 0.504 [-7.5%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3098 | 3072 | - | - |
| trained numbers (count) | 38556672 | 38556672 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 850: spike: one training batch at 2.18 nats against a mean of 0.914 before it
- step 1250: spike: one training batch at 1.77 nats against a mean of 0.742 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2100: spike: one training batch at 2.12 nats against a mean of 0.635 before it
- step 2200: bypass matrix at 90% of its final norm
- step 2300: re-mixing matrix at 90% of its final change
- step 3000: active_count within 1% of K from here on
- step 4550: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.467 nats
- step 5000: kept set never stops changing (final rate 0.277 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 3.52 | - | 3060 | 0.718 | 0 | 0 |
| 10 | 2.39 | 2.81 | 2570 | 0.661 | 0.126 | 0.0123 |
| 20 | 1.77 | 1.97 | 2610 | 0.639 | 0.310 | 0.0271 |
| 40 | 1.22 | 1.28 | 2950 | 0.697 | 0.648 | 0.0374 |
| 60 | 1.03 | 1.08 | 3040 | 0.720 | 0.970 | 0.0435 |
| 120 | 1.04 | 1.12 | 3320 | 0.734 | 2.45 | 0.0619 |
| 220 | 0.942 | 0.968 | 3130 | 0.741 | 4.04 | 0.0815 |
| 420 | 1.01 | 0.949 | 3170 | 0.747 | 5.97 | 0.101 |
| 800 | 0.851 | 0.914 | 3080 | 0.755 | 8.73 | 0.121 |
| 1450 | 0.692 | 0.718 | 3080 | 0.742 | 11.6 | 0.138 |
| 2700 | 0.582 | 0.635 | 3070 | 0.737 | 14.5 | 0.156 |
| 5000 | 0.467 | 0.493 | 3100 | 0.725 | 15.4 | 0.161 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 127 | 0.497 | 0.301 | 0.201 | 0.336 | 2.39 | 2.18 |
| 1 | 134 | 0.423 | 0.399 | 0.177 | 0.303 | 2.42 | 1.93 |
| 2 | 138 | 0.452 | 0.352 | 0.195 | 0.0608 | 2.45 | 2.28 |
| 3 | 136 | 0.563 | 0.316 | 0.121 | 0.0476 | 2.93 | 2.34 |
| 4 | 133 | 0.573 | 0.286 | 0.141 | 0.0417 | 2.89 | 2.35 |
| 5 | 130 | 0.535 | 0.290 | 0.174 | 0.0424 | 3.12 | 2.40 |
| 6 | 127 | 0.569 | 0.279 | 0.151 | 0.0412 | 3.16 | 2.47 |
| 7 | 126 | 0.563 | 0.268 | 0.169 | 0.0418 | 3.15 | 2.50 |
| 8 | 127 | 0.556 | 0.297 | 0.147 | 0.0384 | 3.25 | 2.51 |
| 9 | 127 | 0.587 | 0.297 | 0.116 | 0.0413 | 3.19 | 2.49 |
| 10 | 128 | 0.539 | 0.307 | 0.154 | 0.0379 | 3.02 | 2.51 |
| 11 | 129 | 0.601 | 0.302 | 0.0965 | 0.0393 | 3.18 | 2.56 |
| 12 | 130 | 0.529 | 0.327 | 0.144 | 0.0364 | 3.23 | 2.64 |
| 13 | 130 | 0.569 | 0.308 | 0.122 | 0.0426 | 3.34 | 2.73 |
| 14 | 127 | 0.565 | 0.300 | 0.136 | 0.0434 | 3.29 | 2.81 |
| 15 | 129 | 0.563 | 0.247 | 0.190 | 0.0525 | 3.27 | 2.89 |
| 16 | 129 | 0.622 | 0.186 | 0.191 | 0.0510 | 3.31 | 2.97 |
| 17 | 127 | 0.605 | 0.207 | 0.188 | 0.0369 | 3.68 | 2.98 |
| 18 | 126 | 0.613 | 0.214 | 0.173 | 0.0377 | 3.76 | 3.02 |
| 19 | 126 | 0.606 | 0.167 | 0.227 | 0.0508 | 3.57 | 3.19 |
| 20 | 126 | 0.613 | 0.131 | 0.256 | 0.0492 | 3.52 | 3.23 |
| 21 | 128 | 0.552 | 0.122 | 0.325 | 0.0404 | 3.49 | 3.28 |
| 22 | 129 | 0.565 | 0.106 | 0.329 | 0.0607 | 3.11 | 3.39 |
| 23 | 129 | 0.479 | 0.0399 | 0.481 | 0.0909 | 2.23 | 3.11 |

## h. Anomalies

- layer 0 alone costs 0.336 nats, 7.89 times the median layer
