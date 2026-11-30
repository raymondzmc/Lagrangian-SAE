# Digest: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K3584-s0

## a. Header

- run: il06-topk-rcorr-fresh-b1-lr0.0001-ck-K3584-s0
- parent: il06-topk-rcorr-fresh-b1-lr0.0001-K3584-s0
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 0; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 3584 against K 3584, +0.0%)
- NaN or spike: yes (0 non-finite values, 12 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.42% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.326 against train_kl_window_mean 0.339 over the last 10% of steps (-3.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.338 | 0.338 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.326 | 0.326 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.326 | 0.326 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3584 | 3584 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 750: spike: one training batch at 1.46 nats against a mean of 0.483 before it
- step 1500: spike: one training batch at 1.47 nats against a mean of 0.494 before it
- step 1800: output_share_from_bypass at 90% of its final value
- step 1850: spike: one training batch at 1.22 nats against a mean of 0.475 before it
- step 2000: bypass matrix at 90% of its final norm
- step 2050: re-mixing matrix at 90% of its final change
- step 4800: best validation_kl on the probe batch: 0.322 nats
- step 5000: kept set never stops changing (final rate 0.205 per 100 steps)
- step 5000: correction_update_to_weight_ratio under 1e-4 from here on

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.80 | - | 3580 | 1.00 | 0 | 0 |
| 10 | 1.25 | 1.31 | 3580 | 1.00 | 0.162 | 0.00332 |
| 20 | 0.887 | 1.02 | 3580 | 1.00 | 0.397 | 0.00741 |
| 40 | 0.679 | 0.811 | 3580 | 1.00 | 0.837 | 0.0131 |
| 60 | 0.636 | 0.650 | 3580 | 1.00 | 1.31 | 0.0163 |
| 120 | 0.553 | 0.582 | 3580 | 1.00 | 2.72 | 0.0214 |
| 220 | 0.509 | 0.522 | 3580 | 1.00 | 4.50 | 0.0276 |
| 420 | 0.482 | 0.482 | 3580 | 1.00 | 6.87 | 0.0344 |
| 800 | 0.485 | 0.470 | 3580 | 1.00 | 10.1 | 0.0432 |
| 1450 | 0.460 | 0.494 | 3580 | 1.00 | 14.1 | 0.0537 |
| 2700 | 0.393 | 0.412 | 3580 | 1.00 | 17.2 | 0.0609 |
| 5000 | 0.326 | 0.330 | 3580 | 1.00 | 17.9 | 0.0628 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 128 | 0.489 | 0.317 | 0.194 | 0.0875 | 2.39 | 2.01 |
| 1 | 128 | 0.450 | 0.296 | 0.254 | 0.0768 | 3.12 | 2.52 |
| 2 | 128 | 0.489 | 0.305 | 0.206 | 0.0860 | 3.35 | 2.80 |
| 3 | 128 | 0.549 | 0.257 | 0.193 | 0.0665 | 3.39 | 2.86 |
| 4 | 128 | 0.608 | 0.254 | 0.138 | 0.0628 | 3.32 | 2.91 |
| 5 | 128 | 0.611 | 0.253 | 0.136 | 0.0569 | 3.31 | 2.87 |
| 6 | 128 | 0.661 | 0.242 | 0.0969 | 0.0479 | 3.45 | 2.95 |
| 7 | 128 | 0.652 | 0.229 | 0.118 | 0.0341 | 3.42 | 2.98 |
| 8 | 128 | 0.650 | 0.230 | 0.120 | 0.0303 | 3.48 | 2.97 |
| 9 | 128 | 0.640 | 0.210 | 0.150 | 0.0286 | 3.40 | 2.99 |
| 10 | 128 | 0.598 | 0.192 | 0.210 | 0.0301 | 3.29 | 3.02 |
| 11 | 128 | 0.658 | 0.194 | 0.148 | 0.0239 | 3.31 | 3.02 |
| 12 | 128 | 0.653 | 0.190 | 0.157 | 0.0222 | 3.34 | 3.05 |
| 13 | 128 | 0.662 | 0.189 | 0.149 | 0.0190 | 3.36 | 3.10 |
| 14 | 128 | 0.673 | 0.177 | 0.150 | 0.0197 | 3.34 | 3.14 |
| 15 | 128 | 0.640 | 0.163 | 0.196 | 0.0247 | 3.35 | 3.26 |
| 16 | 128 | 0.718 | 0.123 | 0.158 | 0.0305 | 3.36 | 3.40 |
| 17 | 128 | 0.713 | 0.106 | 0.181 | 0.0215 | 3.54 | 3.45 |
| 18 | 128 | 0.720 | 0.0974 | 0.182 | 0.0220 | 3.54 | 3.53 |
| 19 | 128 | 0.717 | 0.0772 | 0.206 | 0.0279 | 3.43 | 3.68 |
| 20 | 128 | 0.688 | 0.0639 | 0.248 | 0.0210 | 3.47 | 3.71 |
| 21 | 128 | 0.672 | 0.0460 | 0.282 | 0.0183 | 3.44 | 3.73 |
| 22 | 128 | 0.634 | 0.0407 | 0.325 | 0.0142 | 3.55 | 3.69 |
| 23 | 128 | 0.651 | 0.0386 | 0.310 | 0.0140 | 3.69 | 3.70 |
| 24 | 128 | 0.598 | 0.0305 | 0.371 | 0.0142 | 3.73 | 3.76 |
| 25 | 128 | 0.618 | 0.0323 | 0.350 | 0.0198 | 3.79 | 3.90 |
| 26 | 128 | 0.624 | 0.0290 | 0.347 | 0.0288 | 3.61 | 4.03 |
| 27 | 128 | 0.447 | 0.0122 | 0.541 | 0.0361 | 2.77 | 3.83 |

## h. Anomalies

- none flagged
