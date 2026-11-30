# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s0

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s0
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K7168-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 7168 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 0 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 0
  - run.seed: 42 -> 0

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 256 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 0. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 7116 against K 7168, -0.7%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.60% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.233 against train_kl_window_mean 0.234 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.234 | 0.254 [-8.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.233 | 0.246 [-5.1%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.230 | 0.246 [-6.2%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 7116 | 7168 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 430: spike: one training batch at 1.43 nats against a mean of 0.413 before it
- step 1500: spike: one training batch at 1.10 nats against a mean of 0.344 before it
- step 1650: output_share_from_bypass at 90% of its final value
- step 1800: bypass matrix at 90% of its final norm
- step 1800: spike: one training batch at 1.08 nats against a mean of 0.344 before it
- step 1850: re-mixing matrix at 90% of its final change
- step 4550: best validation_kl on the probe batch: 0.230 nats
- step 4800: correction_update_to_weight_ratio under 1e-4 from here on
- step 4900: active_count within 1% of K from here on
- step 5000: kept set never stops changing (final rate 0.169 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.755 | - | 7070 | 0.797 | 0 | 0 |
| 10 | 0.550 | 0.700 | 7480 | 0.799 | 0.142 | 0.00267 |
| 20 | 0.472 | 0.531 | 7280 | 0.802 | 0.337 | 0.00559 |
| 40 | 0.383 | 0.405 | 7290 | 0.807 | 0.740 | 0.00991 |
| 60 | 0.353 | 0.367 | 7220 | 0.808 | 1.17 | 0.0123 |
| 120 | 0.357 | 0.379 | 7160 | 0.811 | 2.92 | 0.0193 |
| 220 | 0.359 | 0.359 | 7180 | 0.813 | 4.88 | 0.0258 |
| 420 | 0.494 | 0.413 | 7300 | 0.824 | 8.01 | 0.0367 |
| 800 | 0.353 | 0.344 | 7100 | 0.817 | 10.8 | 0.0421 |
| 1450 | 0.324 | 0.344 | 7100 | 0.819 | 13.8 | 0.0496 |
| 2700 | 0.290 | 0.298 | 7130 | 0.817 | 16.5 | 0.0560 |
| 5000 | 0.230 | 0.228 | 7120 | 0.809 | 16.9 | 0.0573 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 257 | 0.514 | 0.295 | 0.191 | 0.0708 | 2.58 | 2.08 |
| 1 | 263 | 0.480 | 0.279 | 0.242 | 0.0594 | 3.11 | 2.50 |
| 2 | 261 | 0.523 | 0.279 | 0.198 | 0.0624 | 3.34 | 2.68 |
| 3 | 264 | 0.574 | 0.240 | 0.186 | 0.0538 | 3.35 | 2.77 |
| 4 | 263 | 0.622 | 0.245 | 0.133 | 0.0525 | 3.27 | 2.86 |
| 5 | 256 | 0.627 | 0.244 | 0.129 | 0.0478 | 3.28 | 2.83 |
| 6 | 253 | 0.670 | 0.236 | 0.0938 | 0.0424 | 3.44 | 2.93 |
| 7 | 249 | 0.663 | 0.222 | 0.115 | 0.0325 | 3.42 | 2.96 |
| 8 | 250 | 0.663 | 0.221 | 0.116 | 0.0267 | 3.47 | 2.96 |
| 9 | 247 | 0.653 | 0.204 | 0.144 | 0.0251 | 3.35 | 2.98 |
| 10 | 249 | 0.617 | 0.185 | 0.199 | 0.0283 | 3.28 | 3.00 |
| 11 | 248 | 0.681 | 0.179 | 0.140 | 0.0212 | 3.30 | 2.98 |
| 12 | 246 | 0.673 | 0.176 | 0.151 | 0.0206 | 3.33 | 3.00 |
| 13 | 248 | 0.681 | 0.178 | 0.141 | 0.0169 | 3.34 | 3.03 |
| 14 | 250 | 0.692 | 0.165 | 0.143 | 0.0185 | 3.31 | 3.08 |
| 15 | 251 | 0.665 | 0.147 | 0.188 | 0.0214 | 3.27 | 3.15 |
| 16 | 253 | 0.744 | 0.109 | 0.147 | 0.0242 | 3.13 | 3.22 |
| 17 | 250 | 0.727 | 0.0997 | 0.173 | 0.0172 | 3.26 | 3.29 |
| 18 | 251 | 0.739 | 0.0885 | 0.172 | 0.0166 | 3.30 | 3.31 |
| 19 | 254 | 0.739 | 0.0680 | 0.193 | 0.0191 | 3.08 | 3.38 |
| 20 | 252 | 0.710 | 0.0559 | 0.234 | 0.0137 | 3.02 | 3.37 |
| 21 | 252 | 0.689 | 0.0388 | 0.273 | 0.0111 | 2.96 | 3.33 |
| 22 | 253 | 0.646 | 0.0340 | 0.320 | 0.00754 | 3.02 | 3.26 |
| 23 | 252 | 0.663 | 0.0318 | 0.305 | 0.00709 | 3.11 | 3.24 |
| 24 | 256 | 0.610 | 0.0252 | 0.365 | 0.00631 | 3.12 | 3.26 |
| 25 | 260 | 0.641 | 0.0269 | 0.332 | 0.00663 | 3.15 | 3.32 |
| 26 | 265 | 0.644 | 0.0255 | 0.331 | 0.0130 | 2.98 | 3.39 |
| 27 | 265 | 0.423 | 0.0107 | 0.566 | 0.0293 | 2.39 | 3.27 |

## h. Anomalies

- none flagged
