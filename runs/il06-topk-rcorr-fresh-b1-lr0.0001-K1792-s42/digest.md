# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 1 times 40,000 contexts (10.2M tokens), each read once; the correction at 0.0001
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]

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
- NaN or spike: yes (0 non-finite values, 4 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.81% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.426 against train_kl_window_mean 0.430 over the last 10% of steps (-0.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.430 | 0.430 [+0.0%] | 0.989 [-56.5%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.422 | 0.422 [+0.0%] | 0.961 [-56.0%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.422 | 0.422 [+0.0%] | 0.957 [-55.8%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 800: spike: one training batch at 1.48 nats against a mean of 0.659 before it
- step 850: spike: one training batch at 1.55 nats against a mean of 0.677 before it
- step 1500: spike: one training batch at 1.31 nats against a mean of 0.584 before it
- step 2150: output_share_from_bypass at 90% of its final value
- step 2300: re-mixing matrix at 90% of its final change
- step 2450: bypass matrix at 90% of its final norm
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.419 nats
- step 5000: kept set never stops changing (final rate 0.220 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 2.35 | 2.23 | 1790 | 1.00 | 0.169 | 0.00379 |
| 20 | 1.65 | 1.72 | 1790 | 1.00 | 0.424 | 0.00874 |
| 40 | 1.04 | 1.09 | 1790 | 1.00 | 0.891 | 0.0160 |
| 60 | 0.877 | 0.902 | 1790 | 1.00 | 1.26 | 0.0188 |
| 120 | 0.771 | 0.765 | 1790 | 1.00 | 2.62 | 0.0247 |
| 220 | 0.707 | 0.694 | 1790 | 1.00 | 4.48 | 0.0308 |
| 420 | 0.651 | 0.624 | 1790 | 1.00 | 6.72 | 0.0373 |
| 800 | 0.611 | 0.677 | 1790 | 1.00 | 10.3 | 0.0480 |
| 1450 | 0.567 | 0.584 | 1790 | 1.00 | 13.9 | 0.0567 |
| 2700 | 0.496 | 0.510 | 1790 | 1.00 | 17.3 | 0.0661 |
| 5000 | 0.422 | 0.432 | 1790 | 1.00 | 18.4 | 0.0701 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.464 | 0.336 | 0.199 | 0.0977 | 2.53 | 2.05 |
| 1 | 64.0 | 0.435 | 0.300 | 0.265 | 0.0777 | 2.87 | 2.30 |
| 2 | 64.0 | 0.456 | 0.307 | 0.238 | 0.0847 | 3.12 | 2.57 |
| 3 | 64.0 | 0.533 | 0.259 | 0.207 | 0.0685 | 3.21 | 2.66 |
| 4 | 64.0 | 0.596 | 0.256 | 0.147 | 0.0663 | 3.27 | 2.67 |
| 5 | 64.0 | 0.598 | 0.256 | 0.146 | 0.0577 | 3.25 | 2.61 |
| 6 | 64.0 | 0.647 | 0.248 | 0.104 | 0.0556 | 3.41 | 2.67 |
| 7 | 64.0 | 0.641 | 0.232 | 0.127 | 0.0399 | 3.33 | 2.69 |
| 8 | 64.0 | 0.641 | 0.230 | 0.129 | 0.0350 | 3.44 | 2.67 |
| 9 | 64.0 | 0.625 | 0.214 | 0.162 | 0.0315 | 3.25 | 2.70 |
| 10 | 64.0 | 0.571 | 0.198 | 0.231 | 0.0327 | 3.16 | 2.79 |
| 11 | 64.0 | 0.626 | 0.210 | 0.165 | 0.0287 | 3.24 | 2.83 |
| 12 | 64.0 | 0.621 | 0.203 | 0.176 | 0.0261 | 3.27 | 2.87 |
| 13 | 64.0 | 0.628 | 0.205 | 0.167 | 0.0225 | 3.32 | 2.96 |
| 14 | 64.0 | 0.636 | 0.195 | 0.168 | 0.0239 | 3.33 | 3.02 |
| 15 | 64.0 | 0.601 | 0.180 | 0.219 | 0.0296 | 3.32 | 3.17 |
| 16 | 64.0 | 0.673 | 0.143 | 0.184 | 0.0406 | 3.34 | 3.37 |
| 17 | 64.0 | 0.689 | 0.114 | 0.197 | 0.0283 | 3.67 | 3.46 |
| 18 | 64.0 | 0.685 | 0.110 | 0.205 | 0.0312 | 3.69 | 3.65 |
| 19 | 64.0 | 0.678 | 0.0894 | 0.233 | 0.0426 | 3.61 | 3.87 |
| 20 | 64.0 | 0.647 | 0.0755 | 0.278 | 0.0341 | 3.78 | 4.01 |
| 21 | 64.0 | 0.633 | 0.0561 | 0.311 | 0.0306 | 3.82 | 4.14 |
| 22 | 64.0 | 0.596 | 0.0494 | 0.354 | 0.0244 | 3.98 | 4.17 |
| 23 | 64.0 | 0.620 | 0.0472 | 0.333 | 0.0223 | 4.17 | 4.21 |
| 24 | 64.0 | 0.566 | 0.0377 | 0.396 | 0.0241 | 4.19 | 4.32 |
| 25 | 64.0 | 0.570 | 0.0402 | 0.390 | 0.0312 | 4.25 | 4.53 |
| 26 | 64.0 | 0.576 | 0.0368 | 0.387 | 0.0454 | 4.06 | 4.72 |
| 27 | 64.0 | 0.430 | 0.0147 | 0.555 | 0.0540 | 2.95 | 4.51 |

## h. Anomalies

- none flagged
