# Digest: il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0003-K1792-s42
- parent: il06-topk-rcorr-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the baseline at 64 a layer on the extended token file, 1 times 40,000 contexts (10.2M tokens), each read once; the correction at 0.0003
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]
  - optim.lr: 0.0001 -> 0.0003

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
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.73% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.472 against train_kl_window_mean 0.482 over the last 10% of steps (-2.1%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.481 | 0.481 [+0.0%] | 0.989 [-51.4%] | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.460 | 0.460 [+0.0%] | 0.961 [-52.1%] | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.460 | 0.460 [+0.0%] | 0.957 [-51.9%] | - |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | 1763 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 310: spike: one training batch at 1.91 nats against a mean of 0.947 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2250: re-mixing matrix at 90% of its final change
- step 2300: bypass matrix at 90% of its final norm
- step 2700: spike: one training batch at 1.30 nats against a mean of 0.631 before it
- step 3450: spike: one training batch at 1.28 nats against a mean of 0.585 before it
- step 5000: best validation_kl on the probe batch: 0.460 nats
- step 5000: kept set never stops changing (final rate 0.228 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000258)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 2.91 | - | 1790 | 1.00 | 0 | 0 |
| 10 | 1.96 | 2.07 | 1790 | 1.00 | 0.409 | 0.00785 |
| 20 | 1.15 | 1.38 | 1790 | 1.00 | 0.975 | 0.0167 |
| 40 | 0.880 | 0.954 | 1790 | 1.00 | 1.92 | 0.0229 |
| 60 | 0.787 | 0.830 | 1790 | 1.00 | 2.82 | 0.0260 |
| 120 | 0.822 | 0.835 | 1790 | 1.00 | 6.81 | 0.0374 |
| 220 | 0.953 | 0.929 | 1790 | 1.00 | 12.4 | 0.0531 |
| 420 | 0.877 | 0.880 | 1790 | 1.00 | 20.3 | 0.0757 |
| 800 | 0.754 | 0.819 | 1790 | 1.00 | 26.6 | 0.0847 |
| 1450 | 0.713 | 0.701 | 1790 | 1.00 | 34.3 | 0.0962 |
| 2700 | 0.658 | 0.646 | 1790 | 1.00 | 43.1 | 0.111 |
| 5000 | 0.460 | 0.480 | 1790 | 1.00 | 45.6 | 0.115 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 64.0 | 0.320 | 0.541 | 0.139 | 0.203 | 7.72 | 5.72 |
| 1 | 64.0 | 0.364 | 0.470 | 0.166 | 0.168 | 7.90 | 5.56 |
| 2 | 64.0 | 0.393 | 0.453 | 0.154 | 0.169 | 8.27 | 5.76 |
| 3 | 64.0 | 0.482 | 0.376 | 0.142 | 0.140 | 8.40 | 5.99 |
| 4 | 64.0 | 0.552 | 0.342 | 0.106 | 0.146 | 8.43 | 6.06 |
| 5 | 64.0 | 0.534 | 0.352 | 0.114 | 0.134 | 8.61 | 5.94 |
| 6 | 64.0 | 0.575 | 0.345 | 0.0805 | 0.137 | 8.92 | 6.02 |
| 7 | 64.0 | 0.577 | 0.322 | 0.101 | 0.0964 | 8.90 | 6.01 |
| 8 | 64.0 | 0.577 | 0.320 | 0.103 | 0.122 | 8.85 | 5.94 |
| 9 | 64.0 | 0.567 | 0.305 | 0.128 | 0.110 | 8.29 | 6.00 |
| 10 | 64.0 | 0.529 | 0.287 | 0.184 | 0.107 | 8.16 | 6.21 |
| 11 | 64.0 | 0.564 | 0.301 | 0.134 | 0.0808 | 8.34 | 6.36 |
| 12 | 64.0 | 0.563 | 0.294 | 0.144 | 0.0738 | 8.37 | 6.45 |
| 13 | 64.0 | 0.570 | 0.297 | 0.133 | 0.0671 | 8.48 | 6.64 |
| 14 | 64.0 | 0.581 | 0.280 | 0.139 | 0.0761 | 8.52 | 6.82 |
| 15 | 64.0 | 0.554 | 0.259 | 0.187 | 0.0804 | 8.40 | 7.23 |
| 16 | 64.0 | 0.615 | 0.218 | 0.167 | 0.0722 | 8.32 | 7.68 |
| 17 | 64.0 | 0.675 | 0.167 | 0.159 | 0.0596 | 8.73 | 7.86 |
| 18 | 64.0 | 0.672 | 0.161 | 0.167 | 0.0504 | 8.74 | 8.26 |
| 19 | 64.0 | 0.673 | 0.138 | 0.189 | 0.0606 | 8.64 | 8.79 |
| 20 | 64.0 | 0.657 | 0.118 | 0.225 | 0.0520 | 8.80 | 9.01 |
| 21 | 64.0 | 0.647 | 0.0871 | 0.266 | 0.0488 | 8.75 | 9.24 |
| 22 | 64.0 | 0.612 | 0.0814 | 0.307 | 0.0392 | 9.13 | 9.24 |
| 23 | 64.0 | 0.620 | 0.0794 | 0.300 | 0.0362 | 9.49 | 9.39 |
| 24 | 64.0 | 0.565 | 0.0666 | 0.368 | 0.0391 | 9.58 | 9.72 |
| 25 | 64.0 | 0.571 | 0.0727 | 0.356 | 0.0430 | 9.70 | 10.3 |
| 26 | 64.0 | 0.555 | 0.0666 | 0.378 | 0.0733 | 9.13 | 10.8 |
| 27 | 64.0 | 0.411 | 0.0354 | 0.553 | 0.270 | 7.28 | 10.5 |

## h. Anomalies

- layers whose output is more than half bypass: [0]
