# Digest: il06-topk-rcorr-fresh-b2-lr3e-05-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b2-lr3e-05-K1792-s42
- parent: il06-topk-rcorr-fresh-b1-lr3e-05-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 10000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 2 times 40,000 contexts (20.4M tokens), each read once; the correction at 3e-05
- config diff from the parent:
  - optim.train_contexts: 40000 -> 80000

## b. Hypothesis and predictions

**Hypothesis**

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

**Predictions**

- lower than the same rate at 1 times the tokens; round 2's pair at 5% gained 7.8% from doubling
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 7 of 239 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.69% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.407 against train_kl_window_mean 0.416 over the last 10% of steps (-2.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.416 | 0.416 [+0.0%] | 0.989 [-58.0%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.406 | 0.406 [+0.0%] | 0.961 [-57.7%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.406 | 0.406 [+0.0%] | 0.957 [-57.5%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 10000 | 10000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 4650: output_share_from_bypass at 90% of its final value
- step 5250: re-mixing matrix at 90% of its final change
- step 5400: bypass matrix at 90% of its final norm
- step 6350: spike: one training batch at 1.37 nats against a mean of 0.446 before it
- step 6750: correction_update_to_weight_ratio under 1e-4 from here on
- step 7000: spike: one training batch at 1.17 nats against a mean of 0.437 before it
- step 8900: spike: one training batch at 1.33 nats against a mean of 0.426 before it
- step 9800: best validation_kl on the probe batch: 0.403 nats
- step 10000: kept set never stops changing (final rate 0.214 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.62 | 2.38 | 1790 | 1.00 | 0.0559 | 0.00140 |
| 20 | 2.27 | 2.03 | 1790 | 1.00 | 0.168 | 0.00391 |
| 40 | 1.44 | 1.44 | 1790 | 1.00 | 0.399 | 0.00889 |
| 80 | 0.982 | 1.06 | 1790 | 1.00 | 0.773 | 0.0150 |
| 160 | 0.821 | 0.788 | 1790 | 1.00 | 1.36 | 0.0199 |
| 320 | 0.721 | 0.706 | 1790 | 1.00 | 2.15 | 0.0241 |
| 650 | 0.625 | 0.641 | 1790 | 1.00 | 3.33 | 0.0291 |
| 1250 | 0.564 | 0.578 | 1790 | 1.00 | 4.94 | 0.0350 |
| 2500 | 0.495 | 0.516 | 1790 | 1.00 | 7.37 | 0.0438 |
| 5000 | 0.434 | 0.461 | 1790 | 1.00 | 9.97 | 0.0525 |
| 10000 | 0.406 | 0.420 | 1790 | 1.00 | 11.2 | 0.0574 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.533 | 0.235 | 0.232 | 0.0711 | 1.40 | 1.18 |
| 1 | 64.0 | 0.448 | 0.224 | 0.327 | 0.0588 | 1.56 | 1.41 |
| 2 | 64.0 | 0.471 | 0.235 | 0.294 | 0.0651 | 1.66 | 1.54 |
| 3 | 64.0 | 0.540 | 0.199 | 0.262 | 0.0635 | 1.78 | 1.61 |
| 4 | 64.0 | 0.605 | 0.205 | 0.190 | 0.0549 | 1.84 | 1.65 |
| 5 | 64.0 | 0.611 | 0.211 | 0.178 | 0.0507 | 1.83 | 1.64 |
| 6 | 64.0 | 0.666 | 0.207 | 0.128 | 0.0472 | 1.92 | 1.70 |
| 7 | 64.0 | 0.658 | 0.190 | 0.152 | 0.0348 | 1.90 | 1.73 |
| 8 | 64.0 | 0.652 | 0.195 | 0.153 | 0.0289 | 1.97 | 1.75 |
| 9 | 64.0 | 0.625 | 0.181 | 0.194 | 0.0276 | 1.88 | 1.78 |
| 10 | 64.0 | 0.564 | 0.166 | 0.270 | 0.0286 | 1.83 | 1.83 |
| 11 | 64.0 | 0.628 | 0.175 | 0.197 | 0.0258 | 1.86 | 1.85 |
| 12 | 64.0 | 0.618 | 0.175 | 0.207 | 0.0235 | 1.89 | 1.89 |
| 13 | 64.0 | 0.625 | 0.176 | 0.199 | 0.0202 | 1.93 | 1.95 |
| 14 | 64.0 | 0.630 | 0.172 | 0.198 | 0.0211 | 1.96 | 2.01 |
| 15 | 64.0 | 0.597 | 0.156 | 0.247 | 0.0252 | 2.02 | 2.11 |
| 16 | 64.0 | 0.668 | 0.125 | 0.208 | 0.0375 | 2.04 | 2.27 |
| 17 | 64.0 | 0.668 | 0.0995 | 0.232 | 0.0245 | 2.34 | 2.33 |
| 18 | 64.0 | 0.663 | 0.0978 | 0.239 | 0.0276 | 2.33 | 2.49 |
| 19 | 64.0 | 0.654 | 0.0764 | 0.270 | 0.0396 | 2.34 | 2.63 |
| 20 | 64.0 | 0.615 | 0.0650 | 0.320 | 0.0315 | 2.46 | 2.75 |
| 21 | 64.0 | 0.596 | 0.0481 | 0.356 | 0.0278 | 2.52 | 2.84 |
| 22 | 64.0 | 0.559 | 0.0418 | 0.399 | 0.0220 | 2.61 | 2.86 |
| 23 | 64.0 | 0.585 | 0.0407 | 0.374 | 0.0205 | 2.71 | 2.89 |
| 24 | 64.0 | 0.529 | 0.0317 | 0.439 | 0.0220 | 2.68 | 2.96 |
| 25 | 64.0 | 0.538 | 0.0330 | 0.429 | 0.0300 | 2.70 | 3.08 |
| 26 | 64.0 | 0.552 | 0.0300 | 0.418 | 0.0433 | 2.64 | 3.22 |
| 27 | 64.0 | 0.379 | 0.0100 | 0.611 | 0.0456 | 1.91 | 3.06 |

## h. Anomalies

- none flagged
