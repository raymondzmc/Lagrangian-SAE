# Digest: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42

## a. Header

- run: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42
- parent: none
- git commit: unknown
- model: Qwen/Qwen3-8B; K = 4608 neurons per token; seed 42; 3000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il8-cutoff-track-rcorr-fresh-b1-lr3e-05-clip10-K4608-s42**

The tracked cut-off baseline on Qwen3-8B, 128 a layer, seed 42, 20,000 contexts, in the stable recipe (the clip at
10, the frozen model in half precision, the fused step, the lean probe, the sliced gradients; the correction at
3e-5): the comparator of `il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K4608-s42`. Plan:
`plans/archive/2026-12-08-large-models.md`. First-recipe number on this seed: 0.5505.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Count within 2% of K over the last 500 steps.
3. Test KL at exactly K within 3% of the first recipe's 0.5505 (this run had no excursion there; the clip should
   change little).

## c. Health flags

- reached the count: yes (active_count 4582 against K 4608, -0.6%)
- NaN or spike: yes (0 non-finite values, 12 of 99 windows with a spike)
- still improving at the end: yes (validation_kl changes by -12.37% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.657 against train_kl_window_mean 0.697 over the last 10% of steps (-5.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | - | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.613 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.608 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 4582 | - | - | - |
| trained numbers (count) | - | - | - | - |
| training steps (count) | 3000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: not scored.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: spike: one training batch at 3.12 nats against a mean of 0.877 before it
- step 850: spike: one training batch at 2.55 nats against a mean of 0.833 before it
- step 1300: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 3.04 nats against a mean of 0.784 before it
- step 1900: re-mixing matrix at 90% of its final change
- step 1900: bypass matrix at 90% of its final norm
- step 2950: active_count within 1% of K from here on
- step 3000: best validation_kl on the probe batch: 0.608 nats
- step 3000: kept set never stops changing (final rate 0.517 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 5.70 | - | 4700 | 0.533 | 0 | 0 |
| 10 | 3.81 | 4.68 | 7180 | 0.551 | 0.179 | 0.00356 |
| 20 | 1.13 | 2.37 | 6050 | 0.626 | 0.522 | 0.00820 |
| 30 | 0.870 | 1.05 | 5500 | 0.690 | 0.897 | 0.0110 |
| 60 | 0.802 | 0.900 | 4630 | 0.704 | 2.26 | 0.0182 |
| 100 | 0.758 | 0.857 | 4880 | 0.715 | 4.27 | 0.0243 |
| 170 | 0.758 | 0.832 | 4620 | 0.715 | 7.16 | 0.0302 |
| 310 | 0.772 | 0.790 | 4690 | 0.712 | 10.4 | 0.0344 |
| 550 | 0.758 | 0.840 | 4400 | 0.707 | 14.2 | 0.0391 |
| 950 | 0.736 | 0.795 | 4570 | 0.704 | 18.5 | 0.0454 |
| 1700 | 0.745 | 0.911 | 4520 | 0.695 | 23.6 | 0.0513 |
| 3000 | 0.608 | 0.697 | 4580 | 0.679 | 27.2 | 0.0532 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 118 | 0.312 | 0.437 | 0.250 | 0.168 | 4.70 | 4.58 |
| 1 | 147 | 0.359 | 0.420 | 0.221 | 0.0398 | 4.51 | 3.68 |
| 2 | 131 | 0.513 | 0.346 | 0.142 | 0.0535 | 4.29 | 3.58 |
| 3 | 134 | 0.550 | 0.314 | 0.136 | 0.0336 | 4.43 | 3.63 |
| 4 | 142 | 0.459 | 0.266 | 0.275 | 0.0379 | 4.57 | 3.75 |
| 5 | 141 | 0.528 | 0.224 | 0.248 | 0.0322 | 4.52 | 3.83 |
| 6 | 135 | 0.738 | 0.129 | 0.133 | 0.0447 | 4.39 | 3.87 |
| 7 | 136 | 0.637 | 0.231 | 0.131 | 0.0257 | 4.43 | 3.92 |
| 8 | 129 | 0.671 | 0.214 | 0.115 | 0.0360 | 4.43 | 3.94 |
| 9 | 131 | 0.652 | 0.216 | 0.132 | 0.0300 | 4.44 | 3.95 |
| 10 | 130 | 0.639 | 0.215 | 0.146 | 0.0374 | 4.44 | 3.94 |
| 11 | 127 | 0.624 | 0.222 | 0.154 | 0.0330 | 4.43 | 3.93 |
| 12 | 127 | 0.632 | 0.209 | 0.159 | 0.0356 | 4.45 | 3.93 |
| 13 | 123 | 0.638 | 0.225 | 0.136 | 0.0327 | 4.55 | 3.92 |
| 14 | 125 | 0.641 | 0.229 | 0.130 | 0.0340 | 4.55 | 3.93 |
| 15 | 124 | 0.661 | 0.232 | 0.107 | 0.0303 | 4.59 | 3.94 |
| 16 | 124 | 0.627 | 0.208 | 0.166 | 0.0270 | 4.61 | 3.97 |
| 17 | 123 | 0.639 | 0.233 | 0.129 | 0.0274 | 4.59 | 4.00 |
| 18 | 124 | 0.681 | 0.222 | 0.0969 | 0.0276 | 4.44 | 4.02 |
| 19 | 123 | 0.657 | 0.182 | 0.161 | 0.0257 | 4.47 | 4.04 |
| 20 | 120 | 0.706 | 0.183 | 0.111 | 0.0243 | 4.62 | 4.06 |
| 21 | 123 | 0.755 | 0.170 | 0.0752 | 0.0254 | 4.58 | 4.11 |
| 22 | 121 | 0.750 | 0.133 | 0.117 | 0.0339 | 4.58 | 4.19 |
| 23 | 120 | 0.730 | 0.103 | 0.167 | 0.0340 | 4.61 | 4.26 |
| 24 | 119 | 0.706 | 0.0808 | 0.213 | 0.0255 | 4.60 | 4.30 |
| 25 | 120 | 0.755 | 0.0755 | 0.169 | 0.0238 | 4.67 | 4.33 |
| 26 | 123 | 0.739 | 0.0657 | 0.196 | 0.0210 | 4.70 | 4.35 |
| 27 | 125 | 0.754 | 0.0583 | 0.188 | 0.0237 | 4.72 | 4.38 |
| 28 | 125 | 0.743 | 0.0458 | 0.212 | 0.0241 | 4.72 | 4.41 |
| 29 | 125 | 0.705 | 0.0378 | 0.257 | 0.0206 | 4.73 | 4.43 |
| 30 | 123 | 0.665 | 0.0314 | 0.303 | 0.0210 | 4.76 | 4.46 |
| 31 | 125 | 0.673 | 0.0277 | 0.299 | 0.0282 | 4.77 | 4.49 |
| 32 | 126 | 0.708 | 0.0274 | 0.265 | 0.0261 | 4.80 | 4.55 |
| 33 | 124 | 0.641 | 0.0225 | 0.337 | 0.0241 | 4.68 | 4.57 |
| 34 | 134 | 0.393 | 0.0137 | 0.593 | 0.0491 | 4.46 | 4.52 |
| 35 | 138 | 0.621 | 0.00558 | 0.373 | 0.0614 | 3.34 | 4.33 |

## h. Anomalies

- layer 0 alone costs 0.168 nats, 5.55 times the median layer
