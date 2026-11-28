# Digest: il06-topk-rcorr-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 1 times 40,000 contexts (10.2M tokens), each read once; the correction at 3e-05
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]
  - optim.lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

**Predictions**

- within 2% of the same run on the old 40,000 contexts where one exists (0.4345 at 1e-4, 0.4695 at 3e-5, 0.4679 at 3e-4): the text is new, the amount the same
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 2 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.86% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.460 against train_kl_window_mean 0.467 over the last 10% of steps (-1.3%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.468 | 0.468 [+0.0%] | 0.989 [-52.7%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.456 | 0.456 [+0.0%] | 0.961 [-52.6%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.456 | 0.456 [+0.0%] | 0.957 [-52.3%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2300: output_share_from_bypass at 90% of its final value
- step 2400: spike: one training batch at 1.13 nats against a mean of 0.518 before it
- step 2650: re-mixing matrix at 90% of its final change
- step 2750: bypass matrix at 90% of its final norm
- step 3100: spike: one training batch at 0.984 nats against a mean of 0.485 before it
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4400: best validation_kl on the probe batch: 0.453 nats
- step 5000: kept set never stops changing (final rate 0.231 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.62 | 2.38 | 1790 | 1.00 | 0.0559 | 0.00140 |
| 20 | 2.27 | 2.03 | 1790 | 1.00 | 0.168 | 0.00391 |
| 40 | 1.44 | 1.44 | 1790 | 1.00 | 0.399 | 0.00889 |
| 60 | 1.09 | 1.13 | 1790 | 1.00 | 0.599 | 0.0129 |
| 120 | 0.867 | 0.863 | 1790 | 1.00 | 1.10 | 0.0178 |
| 220 | 0.783 | 0.757 | 1790 | 1.00 | 1.69 | 0.0218 |
| 420 | 0.675 | 0.663 | 1790 | 1.00 | 2.54 | 0.0256 |
| 800 | 0.593 | 0.620 | 1790 | 1.00 | 3.75 | 0.0308 |
| 1450 | 0.548 | 0.560 | 1790 | 1.00 | 5.21 | 0.0362 |
| 2700 | 0.488 | 0.511 | 1790 | 1.00 | 6.84 | 0.0422 |
| 5000 | 0.456 | 0.473 | 1790 | 1.00 | 7.55 | 0.0453 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.574 | 0.177 | 0.249 | 0.0738 | 0.767 | 0.675 |
| 1 | 64.0 | 0.467 | 0.182 | 0.350 | 0.0596 | 0.951 | 0.921 |
| 2 | 64.0 | 0.493 | 0.195 | 0.312 | 0.0668 | 1.10 | 1.07 |
| 3 | 64.0 | 0.559 | 0.161 | 0.280 | 0.0628 | 1.18 | 1.10 |
| 4 | 64.0 | 0.628 | 0.170 | 0.202 | 0.0567 | 1.25 | 1.11 |
| 5 | 64.0 | 0.640 | 0.173 | 0.187 | 0.0504 | 1.21 | 1.10 |
| 6 | 64.0 | 0.698 | 0.168 | 0.134 | 0.0489 | 1.28 | 1.13 |
| 7 | 64.0 | 0.682 | 0.157 | 0.161 | 0.0355 | 1.24 | 1.15 |
| 8 | 64.0 | 0.679 | 0.159 | 0.162 | 0.0290 | 1.28 | 1.16 |
| 9 | 64.0 | 0.650 | 0.149 | 0.201 | 0.0274 | 1.22 | 1.18 |
| 10 | 64.0 | 0.580 | 0.138 | 0.281 | 0.0281 | 1.19 | 1.23 |
| 11 | 64.0 | 0.649 | 0.146 | 0.205 | 0.0252 | 1.20 | 1.24 |
| 12 | 64.0 | 0.640 | 0.144 | 0.216 | 0.0234 | 1.21 | 1.26 |
| 13 | 64.0 | 0.649 | 0.145 | 0.206 | 0.0197 | 1.23 | 1.30 |
| 14 | 64.0 | 0.651 | 0.144 | 0.205 | 0.0206 | 1.26 | 1.34 |
| 15 | 64.0 | 0.611 | 0.132 | 0.257 | 0.0239 | 1.33 | 1.41 |
| 16 | 64.0 | 0.691 | 0.102 | 0.207 | 0.0374 | 1.40 | 1.51 |
| 17 | 64.0 | 0.680 | 0.0828 | 0.238 | 0.0236 | 1.62 | 1.56 |
| 18 | 64.0 | 0.675 | 0.0811 | 0.244 | 0.0268 | 1.61 | 1.68 |
| 19 | 64.0 | 0.663 | 0.0617 | 0.275 | 0.0391 | 1.59 | 1.78 |
| 20 | 64.0 | 0.620 | 0.0505 | 0.330 | 0.0307 | 1.71 | 1.86 |
| 21 | 64.0 | 0.593 | 0.0368 | 0.371 | 0.0267 | 1.76 | 1.93 |
| 22 | 64.0 | 0.556 | 0.0320 | 0.412 | 0.0211 | 1.83 | 1.97 |
| 23 | 64.0 | 0.583 | 0.0310 | 0.386 | 0.0195 | 1.88 | 1.99 |
| 24 | 64.0 | 0.526 | 0.0239 | 0.451 | 0.0212 | 1.84 | 2.02 |
| 25 | 64.0 | 0.539 | 0.0240 | 0.437 | 0.0293 | 1.85 | 2.09 |
| 26 | 64.0 | 0.551 | 0.0213 | 0.428 | 0.0424 | 1.81 | 2.14 |
| 27 | 64.0 | 0.370 | 0.00699 | 0.623 | 0.0408 | 1.30 | 2.02 |

## h. Anomalies

- none flagged
