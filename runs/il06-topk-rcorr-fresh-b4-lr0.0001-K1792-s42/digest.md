# Digest: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b4-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-fresh-b2-lr0.0001-K1792-s42
- git commit: b12478d89a
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 20000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 4 times 40,000 contexts (40.8M tokens), each read once; the correction at 0.0001
- config diff from the parent:
  - optim.train_contexts: 80000 -> 160000

## b. Hypothesis and predictions

**Hypothesis**

Part B4 (Amendment 1): the baseline's learning curve. Each budget is a full run on its own cosine schedule; the curve over budgets is read at the end of each run, the curve inside a run at matched tokens.

**Predictions**

- lower than the same rate at 2 times the tokens; round 2's pair at 5% gained 7.8% from doubling
- validation above training by no more than 2% at the end: on fresh text nothing is memorised (round 2's second pass showed +10.6%)
- converged by the amendment's rule (under 1% improvement over the last 20% of tokens)? Expected: no at 1 and 2 times, open at 4
- the best rate moves down as the budget grows (a longer schedule tolerates a lower rate)

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 13 of 439 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.92% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.349 against train_kl_window_mean 0.352 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.351 | 0.351 [+0.0%] | 0.989 [-64.5%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.343 | 0.343 [+0.0%] | 0.961 [-64.3%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.343 | 0.343 [+0.0%] | 0.957 [-64.2%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 20000 | 20000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 2350: spike: one training batch at 1.41 nats against a mean of 0.566 before it
- step 3500: spike: one training batch at 1.51 nats against a mean of 0.565 before it
- step 5700: spike: one training batch at 1.37 nats against a mean of 0.498 before it
- step 8600: output_share_from_bypass at 90% of its final value
- step 8650: re-mixing matrix at 90% of its final change
- step 9200: bypass matrix at 90% of its final norm
- step 19300: correction_update_to_weight_ratio under 1e-4 from here on
- step 20000: best validation_kl on the probe batch: 0.343 nats
- step 20000: kept set never stops changing (final rate 0.181 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.35 | 2.23 | 1790 | 1.00 | 0.169 | 0.00379 |
| 20 | 1.65 | 1.72 | 1790 | 1.00 | 0.424 | 0.00874 |
| 50 | 0.945 | 0.987 | 1790 | 1.00 | 1.08 | 0.0174 |
| 100 | 0.785 | 0.816 | 1790 | 1.00 | 2.16 | 0.0231 |
| 210 | 0.721 | 0.724 | 1790 | 1.00 | 4.32 | 0.0305 |
| 450 | 0.629 | 0.653 | 1790 | 1.00 | 7.02 | 0.0386 |
| 950 | 0.566 | 0.595 | 1790 | 1.00 | 11.2 | 0.0495 |
| 2050 | 0.572 | 0.584 | 1790 | 1.00 | 17.9 | 0.0680 |
| 4350 | 0.501 | 0.519 | 1790 | 1.00 | 26.6 | 0.0864 |
| 9350 | 0.435 | 0.440 | 1790 | 1.00 | 36.0 | 0.108 |
| 20000 | 0.343 | 0.356 | 1790 | 1.00 | 39.1 | 0.118 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.364 | 0.483 | 0.153 | 0.138 | 7.06 | 4.69 |
| 1 | 64.0 | 0.397 | 0.415 | 0.188 | 0.143 | 6.86 | 4.74 |
| 2 | 64.0 | 0.419 | 0.407 | 0.174 | 0.118 | 7.17 | 5.03 |
| 3 | 64.0 | 0.485 | 0.365 | 0.150 | 0.103 | 7.16 | 5.47 |
| 4 | 64.0 | 0.546 | 0.337 | 0.117 | 0.0885 | 6.96 | 5.70 |
| 5 | 64.0 | 0.525 | 0.351 | 0.124 | 0.0856 | 7.31 | 5.62 |
| 6 | 64.0 | 0.563 | 0.349 | 0.0876 | 0.0791 | 7.50 | 5.84 |
| 7 | 64.0 | 0.565 | 0.326 | 0.108 | 0.0570 | 7.57 | 5.88 |
| 8 | 64.0 | 0.555 | 0.334 | 0.111 | 0.0569 | 7.70 | 5.86 |
| 9 | 64.0 | 0.549 | 0.310 | 0.140 | 0.0475 | 7.38 | 5.95 |
| 10 | 64.0 | 0.511 | 0.291 | 0.198 | 0.0500 | 7.18 | 6.07 |
| 11 | 64.0 | 0.546 | 0.308 | 0.146 | 0.0439 | 7.38 | 6.19 |
| 12 | 64.0 | 0.538 | 0.304 | 0.158 | 0.0374 | 7.53 | 6.32 |
| 13 | 64.0 | 0.540 | 0.312 | 0.148 | 0.0348 | 7.58 | 6.51 |
| 14 | 64.0 | 0.552 | 0.298 | 0.149 | 0.0378 | 7.52 | 6.70 |
| 15 | 64.0 | 0.520 | 0.279 | 0.202 | 0.0594 | 7.48 | 7.01 |
| 16 | 64.0 | 0.576 | 0.238 | 0.186 | 0.0561 | 7.16 | 7.53 |
| 17 | 64.0 | 0.649 | 0.176 | 0.175 | 0.0392 | 7.45 | 7.69 |
| 18 | 64.0 | 0.639 | 0.173 | 0.189 | 0.0399 | 7.43 | 7.97 |
| 19 | 64.0 | 0.637 | 0.147 | 0.216 | 0.0509 | 7.19 | 8.43 |
| 20 | 64.0 | 0.612 | 0.128 | 0.261 | 0.0428 | 7.25 | 8.57 |
| 21 | 64.0 | 0.612 | 0.0972 | 0.291 | 0.0401 | 7.26 | 8.73 |
| 22 | 64.0 | 0.581 | 0.0874 | 0.332 | 0.0317 | 7.45 | 8.54 |
| 23 | 64.0 | 0.601 | 0.0845 | 0.315 | 0.0283 | 7.92 | 8.57 |
| 24 | 64.0 | 0.546 | 0.0698 | 0.384 | 0.0318 | 8.10 | 8.86 |
| 25 | 64.0 | 0.547 | 0.0791 | 0.374 | 0.0392 | 8.21 | 9.52 |
| 26 | 64.0 | 0.549 | 0.0738 | 0.378 | 0.0565 | 7.83 | 10.4 |
| 27 | 64.0 | 0.361 | 0.0345 | 0.604 | 0.144 | 6.30 | 10.3 |

## h. Anomalies

- none flagged
