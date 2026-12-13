# Digest: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42

## a. Header

- run: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42
- parent: none
- git commit: cea6504d1d
- model: Qwen/Qwen3-14B; K = 5120 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K5120-s42**

The method with its cut-off tracked on Qwen3-14B (40 layers of 17,408 neurons), 128 a layer (0.74% of a layer),
seed 42, 20,000 contexts, the correction at 2e-5, **every update's gradient norm clipped at 10**. Compared with
`il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42` and `il14-topk-rcorr-fresh-b1-lr2e-05-clip10-K5120-s42` on the
same seed. Plan: `plans/archive/2026-12-08-large-models.md`.

**Why the clip.** Without it the method's run at 128 a layer left 0.7 nats for 5.6 at step 840 at 2e-5 (still there
at step 1,050) as it had at step 600 at 3e-5. Both times one update's gradient was 60 to 130 times the median (341,
then 422 and 631, against 4.9 to 5.4), and Adam turns such a gradient into a coherent step of about 3 times the rate
for ten updates. The same signature is at Qwen3-8B's one top-k excursion (712) and at its collapsed seed (1,803).
At 2e-5 the median norm of an update on this model is 4.9 and 97% are under 10. Every arm takes the clip.

**Predictions.**
1. Stability: no window of 50 steps with a mean KL above 2 nats after step 100, through the updates that broke the
   unclipped runs (600 to 620 and 806 to 841 in this data order).
2. Count: highest 50-step mean in the first 1,000 steps under 1.35 K; multiplier peak under 5; mean threshold at the
   end between 0.9 and 1.2; count over the last 500 steps within 2% of K; scoring scale within 0.98 to 1.02.
(cut here; the rest is in hypothesis.md)

## c. Health flags

- reached the count: no (active_count 5196 against K 5120, +1.5%)
- NaN or spike: yes (0 non-finite values, 11 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +1.44% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.435 against train_kl_window_mean 0.527 over the last 10% of steps (-17.5%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.518 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.430 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.431 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 5196 | - | - | - |
| trained numbers (count) | 2098053120 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 650: spike: one training batch at 2.83 nats against a mean of 0.751 before it
- step 950: output_share_from_bypass at 90% of its final value
- step 1700: spike: one training batch at 2.82 nats against a mean of 0.691 before it
- step 2050: re-mixing matrix at 90% of its final change
- step 2050: bypass matrix at 90% of its final norm
- step 2150: spike: one training batch at 2.82 nats against a mean of 0.702 before it
- step 2350: selection numbers at 90% of their final movement
- step 4150: best validation_kl on the probe batch: 0.427 nats
- step 5000: active_count never settles within 1% of K
- step 5000: multiplier within 1% of its final value (0.0881) from here on
- step 5000: kept set never stops changing (final rate 0.306 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 4.69 | - | 4300 | - | 0 | 0.618 | 0 | 0 |
| 10 | 2.80 | 4.29 | 7050 | 0.481 | 0.000730 | 0.613 | 0.184 | 0.00300 |
| 20 | 1.08 | 2.10 | 5540 | 0.534 | 0.00209 | 0.701 | 0.514 | 0.00769 |
| 40 | 0.771 | 0.993 | 5020 | 0.645 | 0.00649 | 0.731 | 1.22 | 0.0126 |
| 60 | 0.695 | 0.876 | 4900 | 0.558 | 0.0119 | 0.721 | 1.97 | 0.0158 |
| 120 | 0.651 | 0.815 | 5130 | 0.510 | 0.0298 | 0.718 | 4.49 | 0.0219 |
| 220 | 0.598 | 0.786 | 5300 | 0.293 | 0.0500 | 0.708 | 7.43 | 0.0258 |
| 420 | 0.562 | 0.748 | 5240 | 0.151 | 0.0736 | 0.677 | 10.8 | 0.0294 |
| 800 | 0.645 | 0.855 | 5330 | 0.229 | 0.105 | 0.641 | 15.4 | 0.0361 |
| 1450 | 0.554 | 0.716 | 5180 | 0.185 | 0.140 | 0.616 | 20.0 | 0.0385 |
| 2700 | 0.485 | 0.640 | 5190 | 0.177 | 0.171 | 0.582 | 24.0 | 0.0409 |
| 5000 | 0.431 | 0.521 | 5200 | 0.0881 | 0.182 | 0.560 | 24.9 | 0.0402 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 91.4 | 0.335 | 0.354 | 0.311 | 0.0365 | 0.180 | 3.99 | 3.88 |
| 1 | 62.4 | 0.407 | 0.354 | 0.239 | 0.0122 | 0.151 | 4.11 | 3.47 |
| 2 | 63.6 | 0.469 | 0.361 | 0.170 | 0.00883 | 0.236 | 3.96 | 3.39 |
| 3 | 63.9 | 0.502 | 0.325 | 0.173 | 0.00702 | 0.303 | 4.13 | 3.33 |
| 4 | 76.8 | 0.473 | 0.264 | 0.263 | 0.00954 | 0.192 | 3.97 | 3.38 |
| 5 | 83.7 | 0.576 | 0.252 | 0.172 | 0.00664 | 0.202 | 4.03 | 3.43 |
| 6 | 83.1 | 0.504 | 0.259 | 0.237 | 0.0114 | 0.201 | 3.82 | 3.40 |
| 7 | 79.7 | 0.473 | 0.243 | 0.284 | 0.00958 | 0.212 | 3.90 | 3.43 |
| 8 | 102 | 0.531 | 0.204 | 0.265 | 0.0129 | 0.185 | 3.87 | 3.47 |
| 9 | 115 | 0.602 | 0.157 | 0.241 | 0.0130 | 0.158 | 3.84 | 3.46 |
| 10 | 103 | 0.666 | 0.192 | 0.142 | 0.0148 | 0.187 | 3.85 | 3.49 |
| 11 | 100 | 0.641 | 0.178 | 0.180 | 0.0145 | 0.190 | 3.84 | 3.52 |
| 12 | 107 | 0.643 | 0.175 | 0.182 | 0.0170 | 0.182 | 3.88 | 3.52 |
| 13 | 102 | 0.628 | 0.171 | 0.202 | 0.0153 | 0.182 | 3.82 | 3.52 |
| 14 | 102 | 0.618 | 0.168 | 0.215 | 0.0168 | 0.179 | 3.81 | 3.52 |
| 15 | 102 | 0.632 | 0.175 | 0.193 | 0.0193 | 0.170 | 3.88 | 3.51 |
| 16 | 99.1 | 0.610 | 0.179 | 0.212 | 0.0164 | 0.167 | 3.88 | 3.52 |
| 17 | 101 | 0.613 | 0.185 | 0.202 | 0.0175 | 0.168 | 3.94 | 3.52 |
| 18 | 104 | 0.645 | 0.177 | 0.179 | 0.0179 | 0.159 | 3.85 | 3.53 |
| 19 | 103 | 0.699 | 0.191 | 0.110 | 0.0178 | 0.164 | 3.96 | 3.54 |
| 20 | 110 | 0.669 | 0.166 | 0.165 | 0.0165 | 0.155 | 3.89 | 3.56 |
| 21 | 120 | 0.693 | 0.154 | 0.153 | 0.0186 | 0.151 | 3.94 | 3.58 |
| 22 | 131 | 0.727 | 0.141 | 0.132 | 0.0154 | 0.148 | 4.01 | 3.60 |
| 23 | 137 | 0.777 | 0.134 | 0.0888 | 0.0156 | 0.145 | 4.03 | 3.63 |
| 24 | 139 | 0.786 | 0.119 | 0.0948 | 0.0174 | 0.144 | 4.03 | 3.68 |
| 25 | 156 | 0.762 | 0.0968 | 0.141 | 0.0188 | 0.149 | 4.02 | 3.70 |
| 26 | 169 | 0.758 | 0.0832 | 0.159 | 0.0184 | 0.157 | 4.02 | 3.75 |
| 27 | 178 | 0.781 | 0.0669 | 0.152 | 0.0170 | 0.165 | 4.01 | 3.77 |
| 28 | 166 | 0.776 | 0.0570 | 0.167 | 0.0138 | 0.159 | 4.03 | 3.80 |
| 29 | 195 | 0.792 | 0.0497 | 0.158 | 0.0154 | 0.177 | 4.05 | 3.81 |
| 30 | 170 | 0.746 | 0.0388 | 0.215 | 0.0119 | 0.165 | 4.06 | 3.81 |
| 31 | 172 | 0.740 | 0.0344 | 0.226 | 0.0121 | 0.170 | 4.06 | 3.82 |
| 32 | 177 | 0.712 | 0.0273 | 0.261 | 0.0108 | 0.172 | 4.08 | 3.82 |
| 33 | 175 | 0.708 | 0.0224 | 0.269 | 0.0111 | 0.174 | 4.13 | 3.83 |
| 34 | 163 | 0.720 | 0.0218 | 0.258 | 0.00804 | 0.169 | 4.15 | 3.84 |
| 35 | 158 | 0.651 | 0.0174 | 0.332 | 0.0121 | 0.172 | 4.08 | 3.86 |
| 36 | 161 | 0.685 | 0.0181 | 0.297 | 0.0109 | 0.178 | 4.14 | 3.88 |
| 37 | 199 | 0.630 | 0.0139 | 0.356 | 0.0145 | 0.214 | 4.05 | 3.90 |
| 38 | 226 | 0.479 | 0.00774 | 0.513 | 0.0281 | 0.259 | 3.73 | 3.86 |
| 39 | 251 | 0.663 | 0.00342 | 0.334 | 0.0282 | 0.301 | 2.63 | 3.73 |

## h. Anomalies

- the probe took 3040 of 14000 seconds, over the 10% allowed
