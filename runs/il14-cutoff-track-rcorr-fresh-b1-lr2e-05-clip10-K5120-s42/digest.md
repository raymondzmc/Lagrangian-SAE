# Digest: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42

## a. Header

- run: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42
- parent: none
- git commit: 292a701e6d
- model: Qwen/Qwen3-14B; K = 5120 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42**

The tracked cut-off baseline on Qwen3-14B, 128 a layer, seed 42, 20,000 contexts, the correction at 2e-5, every update's gradient norm
clipped at 10 (every arm on this model takes both; see the method's hypothesis and the plan for why). A comparator of
`il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42`. Plan: `plans/archive/2026-12-08-large-models.md`.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100.
2. Fit: peak memory under 78 GB on an 80 GB card.
3. Order: the tracked cut-off below top-k on test KL at exactly K, by 4% to 9% (4.5% to 8.1% on Qwen3-8B, every seed).
   No prediction of either's KL: nothing has finished on this model.

## c. Health flags

- reached the count: no (active_count 5194 against K 5120, +1.4%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.29% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.469 against train_kl_window_mean 0.574 over the last 10% of steps (-18.4%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.566 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.479 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.469 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 5194 | - | - | - |
| trained numbers (count) | 2097356800 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: spike: one training batch at 2.25 nats against a mean of 0.796 before it
- step 1450: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.34 nats against a mean of 0.745 before it
- step 2050: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 4200: spike: one training batch at 2.46 nats against a mean of 0.589 before it
- step 4650: best validation_kl on the probe batch: 0.455 nats
- step 5000: active_count never settles within 1% of K
- step 5000: kept set never stops changing (final rate 0.281 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 4.69 | - | 4300 | 0.618 | 0 | 0 |
| 10 | 2.81 | 4.30 | 7080 | 0.612 | 0.185 | 0.00300 |
| 20 | 1.06 | 2.10 | 5490 | 0.699 | 0.514 | 0.00758 |
| 40 | 0.773 | 0.998 | 5110 | 0.734 | 1.22 | 0.0127 |
| 60 | 0.703 | 0.880 | 4860 | 0.720 | 1.97 | 0.0158 |
| 120 | 0.632 | 0.817 | 5300 | 0.726 | 4.52 | 0.0218 |
| 220 | 0.600 | 0.799 | 5410 | 0.725 | 7.45 | 0.0261 |
| 420 | 0.643 | 0.784 | 5240 | 0.721 | 10.9 | 0.0308 |
| 800 | 0.763 | 0.797 | 5340 | 0.692 | 15.4 | 0.0337 |
| 1450 | 0.617 | 0.737 | 5270 | 0.705 | 19.9 | 0.0391 |
| 2700 | 0.570 | 0.689 | 5190 | 0.692 | 24.4 | 0.0433 |
| 5000 | 0.469 | 0.564 | 5190 | 0.677 | 25.3 | 0.0432 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 125 | 0.335 | 0.359 | 0.306 | 0.0299 | 4.21 | 4.09 |
| 1 | 122 | 0.404 | 0.369 | 0.227 | 0.0135 | 4.23 | 3.59 |
| 2 | 130 | 0.470 | 0.367 | 0.163 | 0.00912 | 4.16 | 3.50 |
| 3 | 116 | 0.503 | 0.333 | 0.164 | 0.00678 | 4.21 | 3.50 |
| 4 | 125 | 0.471 | 0.275 | 0.255 | 0.0111 | 4.07 | 3.48 |
| 5 | 134 | 0.561 | 0.274 | 0.165 | 0.00632 | 4.11 | 3.52 |
| 6 | 131 | 0.505 | 0.271 | 0.224 | 0.0136 | 3.88 | 3.45 |
| 7 | 136 | 0.479 | 0.245 | 0.276 | 0.00878 | 3.94 | 3.47 |
| 8 | 133 | 0.535 | 0.207 | 0.259 | 0.0124 | 3.89 | 3.50 |
| 9 | 132 | 0.610 | 0.158 | 0.233 | 0.0119 | 3.86 | 3.50 |
| 10 | 131 | 0.674 | 0.190 | 0.135 | 0.0139 | 3.88 | 3.52 |
| 11 | 133 | 0.654 | 0.175 | 0.171 | 0.0124 | 3.87 | 3.54 |
| 12 | 136 | 0.657 | 0.171 | 0.172 | 0.0159 | 3.91 | 3.54 |
| 13 | 136 | 0.642 | 0.166 | 0.192 | 0.0147 | 3.84 | 3.54 |
| 14 | 130 | 0.633 | 0.164 | 0.203 | 0.0157 | 3.84 | 3.54 |
| 15 | 124 | 0.646 | 0.172 | 0.182 | 0.0184 | 3.92 | 3.54 |
| 16 | 121 | 0.622 | 0.176 | 0.202 | 0.0165 | 3.92 | 3.54 |
| 17 | 126 | 0.630 | 0.180 | 0.189 | 0.0170 | 3.99 | 3.55 |
| 18 | 124 | 0.655 | 0.175 | 0.170 | 0.0182 | 3.89 | 3.55 |
| 19 | 123 | 0.708 | 0.187 | 0.105 | 0.0173 | 4.01 | 3.57 |
| 20 | 124 | 0.674 | 0.166 | 0.160 | 0.0165 | 3.91 | 3.58 |
| 21 | 129 | 0.696 | 0.154 | 0.149 | 0.0181 | 3.98 | 3.60 |
| 22 | 134 | 0.730 | 0.141 | 0.129 | 0.0153 | 4.04 | 3.63 |
| 23 | 133 | 0.780 | 0.134 | 0.0868 | 0.0159 | 4.04 | 3.66 |
| 24 | 135 | 0.789 | 0.119 | 0.0925 | 0.0171 | 4.07 | 3.71 |
| 25 | 137 | 0.761 | 0.0981 | 0.141 | 0.0194 | 4.05 | 3.74 |
| 26 | 134 | 0.755 | 0.0860 | 0.159 | 0.0195 | 4.05 | 3.79 |
| 27 | 135 | 0.776 | 0.0702 | 0.154 | 0.0184 | 4.05 | 3.83 |
| 28 | 134 | 0.772 | 0.0602 | 0.168 | 0.0148 | 4.08 | 3.87 |
| 29 | 135 | 0.783 | 0.0548 | 0.162 | 0.0183 | 4.10 | 3.89 |
| 30 | 136 | 0.738 | 0.0439 | 0.218 | 0.0133 | 4.12 | 3.91 |
| 31 | 133 | 0.730 | 0.0404 | 0.229 | 0.0135 | 4.13 | 3.93 |
| 32 | 136 | 0.699 | 0.0334 | 0.267 | 0.0126 | 4.15 | 3.94 |
| 33 | 134 | 0.698 | 0.0279 | 0.274 | 0.0134 | 4.19 | 3.95 |
| 34 | 133 | 0.713 | 0.0271 | 0.260 | 0.0111 | 4.22 | 3.97 |
| 35 | 127 | 0.645 | 0.0223 | 0.333 | 0.0178 | 4.16 | 3.99 |
| 36 | 122 | 0.678 | 0.0235 | 0.298 | 0.0131 | 4.24 | 4.02 |
| 37 | 125 | 0.618 | 0.0180 | 0.364 | 0.0191 | 4.13 | 4.06 |
| 38 | 123 | 0.467 | 0.00993 | 0.523 | 0.0399 | 3.81 | 4.02 |
| 39 | 129 | 0.682 | 0.00390 | 0.314 | 0.0785 | 2.72 | 3.84 |

## h. Anomalies

- the probe took 3050 of 13800 seconds, over the 10% allowed
