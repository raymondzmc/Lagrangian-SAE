# Digest: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s1

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s1
- parent: il06-cutoff-track-rcorr-fresh-b1-lr0.0001-K896-s42
- git commit: 1babb2d1f9
- model: Qwen/Qwen3-0.6B; K = 896 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: seed 1 in place of 42 (the data order changes with it)
- config diff from the parent:
  - data.order_seed: 42 -> 1
  - run.seed: 42 -> 1

## b. Hypothesis and predictions

**Hypothesis**

Seeds 0 and 1 at 32 a layer, so that "not worse on average at 32 and 256" rests on three seeds of every arm: the tracked cut-off baseline, seed 1. No change to any arm.

**Predictions**

- within 5% of seed 42's run of this arm
- the order of the three arms is seed 42's: the frozen form lowest, then the cut-off, then top-k

## c. Health flags

- reached the count: yes (active_count 896.3 against K 896.0, +0.0%)
- NaN or spike: yes (0 non-finite values, 3 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.07% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.512 against train_kl_window_mean 0.518 over the last 10% of steps (-1.2%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.516 | 0.552 [-6.6%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.508 | 0.549 [-7.6%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.511 | 0.549 [-7.1%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 896.3 | 896.0 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1400: spike: one training batch at 1.58 nats against a mean of 0.674 before it
- step 1900: spike: one training batch at 1.56 nats against a mean of 0.662 before it
- step 2300: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 3250: spike: one training batch at 1.25 nats against a mean of 0.568 before it
- step 4200: active_count within 1% of K from here on
- step 4750: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: best validation_kl on the probe batch: 0.507 nats
- step 5000: kept set never stops changing (final rate 0.232 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.45 | - | 921 | 0.636 | 0 | 0 |
| 10 | 3.21 | 3.62 | 1150 | 0.627 | 0.150 | 0.00365 |
| 20 | 2.58 | 2.52 | 1170 | 0.641 | 0.402 | 0.00868 |
| 40 | 1.75 | 1.55 | 1040 | 0.672 | 0.857 | 0.0173 |
| 60 | 1.56 | 1.27 | 986 | 0.675 | 1.21 | 0.0206 |
| 120 | 1.39 | 1.04 | 946 | 0.674 | 2.41 | 0.0274 |
| 220 | 0.866 | 0.891 | 889 | 0.709 | 3.95 | 0.0345 |
| 420 | 0.776 | 0.833 | 880 | 0.709 | 6.09 | 0.0416 |
| 800 | 0.702 | 0.720 | 911 | 0.714 | 9.04 | 0.0508 |
| 1450 | 0.688 | 0.727 | 886 | 0.720 | 12.8 | 0.0622 |
| 2700 | 0.592 | 0.573 | 897 | 0.719 | 16.7 | 0.0739 |
| 5000 | 0.511 | 0.522 | 896 | 0.707 | 18.1 | 0.0793 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 32.3 | 0.476 | 0.309 | 0.215 | 0.0917 | 1.95 | 1.61 |
| 1 | 33.1 | 0.430 | 0.279 | 0.291 | 0.0700 | 2.29 | 1.91 |
| 2 | 33.5 | 0.437 | 0.300 | 0.263 | 0.0815 | 2.78 | 2.26 |
| 3 | 33.4 | 0.523 | 0.259 | 0.217 | 0.0743 | 3.04 | 2.40 |
| 4 | 33.4 | 0.591 | 0.255 | 0.154 | 0.0725 | 3.19 | 2.38 |
| 5 | 32.5 | 0.583 | 0.260 | 0.157 | 0.0676 | 3.10 | 2.33 |
| 6 | 32.4 | 0.637 | 0.251 | 0.111 | 0.0666 | 3.31 | 2.40 |
| 7 | 31.9 | 0.627 | 0.238 | 0.134 | 0.0465 | 3.29 | 2.45 |
| 8 | 31.4 | 0.621 | 0.242 | 0.137 | 0.0421 | 3.32 | 2.46 |
| 9 | 30.9 | 0.598 | 0.225 | 0.177 | 0.0417 | 3.13 | 2.53 |
| 10 | 30.7 | 0.535 | 0.211 | 0.254 | 0.0432 | 3.03 | 2.62 |
| 11 | 31.3 | 0.580 | 0.233 | 0.187 | 0.0372 | 3.00 | 2.67 |
| 12 | 30.5 | 0.572 | 0.232 | 0.196 | 0.0335 | 3.03 | 2.73 |
| 13 | 31.4 | 0.583 | 0.230 | 0.187 | 0.0285 | 3.11 | 2.83 |
| 14 | 32.0 | 0.589 | 0.223 | 0.189 | 0.0300 | 3.09 | 2.88 |
| 15 | 32.3 | 0.555 | 0.205 | 0.239 | 0.0359 | 3.11 | 3.09 |
| 16 | 31.9 | 0.626 | 0.165 | 0.209 | 0.0514 | 3.30 | 3.31 |
| 17 | 31.6 | 0.659 | 0.125 | 0.216 | 0.0380 | 3.83 | 3.45 |
| 18 | 32.0 | 0.643 | 0.126 | 0.231 | 0.0421 | 3.83 | 3.76 |
| 19 | 31.6 | 0.628 | 0.105 | 0.266 | 0.0547 | 3.79 | 4.06 |
| 20 | 31.9 | 0.593 | 0.0901 | 0.316 | 0.0455 | 3.97 | 4.30 |
| 21 | 31.7 | 0.578 | 0.0697 | 0.352 | 0.0422 | 4.02 | 4.54 |
| 22 | 31.4 | 0.539 | 0.0619 | 0.399 | 0.0326 | 4.13 | 4.63 |
| 23 | 31.1 | 0.569 | 0.0613 | 0.370 | 0.0271 | 4.33 | 4.71 |
| 24 | 31.7 | 0.513 | 0.0476 | 0.439 | 0.0257 | 4.27 | 4.84 |
| 25 | 32.0 | 0.519 | 0.0498 | 0.431 | 0.0299 | 4.31 | 5.08 |
| 26 | 32.7 | 0.513 | 0.0451 | 0.442 | 0.0474 | 4.15 | 5.34 |
| 27 | 33.6 | 0.386 | 0.0168 | 0.597 | 0.0767 | 2.86 | 5.19 |

## h. Anomalies

- none flagged
