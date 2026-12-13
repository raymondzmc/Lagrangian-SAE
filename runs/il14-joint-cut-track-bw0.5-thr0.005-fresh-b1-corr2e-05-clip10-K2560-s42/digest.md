# Digest: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K2560-s42

## a. Header

- run: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K2560-s42
- parent: none
- git commit: 98a5a77b6b
- model: Qwen/Qwen3-14B; K = 2560 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il14-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr2e-05-clip10-K2560-s42**

The method with its cut-off tracked on Qwen3-14B (40 layers of 17,408 neurons), 64 a layer (0.37% of a layer),
seed 42, 20,000 contexts, the correction at 2e-5, **every update's gradient norm clipped at 10**. Compared with
`il14-cutoff-track-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42` and `il14-topk-rcorr-fresh-b1-lr2e-05-clip10-K2560-s42` on the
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

- reached the count: yes (active_count 2569 against K 2560, +0.3%)
- NaN or spike: yes (0 non-finite values, 8 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by -0.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.551 against train_kl_window_mean 0.668 over the last 10% of steps (-17.6%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.658 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.557 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.549 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2569 | - | - | - |
| trained numbers (count) | 2098053120 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 1050: output_share_from_bypass at 90% of its final value
- step 1050: spike: one training batch at 3.64 nats against a mean of 0.928 before it
- step 1750: spike: one training batch at 2.49 nats against a mean of 0.973 before it
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2150: spike: one training batch at 2.19 nats against a mean of 0.859 before it
- step 2400: selection numbers at 90% of their final movement
- step 4900: best validation_kl on the probe batch: 0.536 nats
- step 5000: active_count within 1% of K from here on
- step 5000: multiplier within 1% of its final value (0.181) from here on
- step 5000: kept set never stops changing (final rate 0.354 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.37 | - | 2070 | - | 0 | 0.599 | 0 | 0 |
| 10 | 3.92 | 4.99 | 3950 | 0.737 | 0.000661 | 0.559 | 0.181 | 0.00338 |
| 20 | 1.78 | 3.31 | 2810 | 0.718 | 0.00202 | 0.682 | 0.512 | 0.00886 |
| 40 | 1.09 | 1.37 | 2480 | 0.876 | 0.00668 | 0.722 | 1.26 | 0.0154 |
| 60 | 0.963 | 1.25 | 2400 | 0.777 | 0.0124 | 0.708 | 2.03 | 0.0191 |
| 120 | 1.53 | 1.26 | 2830 | 0.928 | 0.0311 | 0.567 | 4.59 | 0.0239 |
| 220 | 0.794 | 1.05 | 2600 | 0.362 | 0.0520 | 0.697 | 7.59 | 0.0303 |
| 420 | 0.723 | 0.936 | 2640 | 0.228 | 0.0759 | 0.663 | 10.8 | 0.0346 |
| 800 | 0.711 | 0.892 | 2600 | 0.252 | 0.109 | 0.625 | 15.1 | 0.0388 |
| 1450 | 0.866 | 0.983 | 2620 | 0.224 | 0.152 | 0.580 | 20.3 | 0.0474 |
| 2700 | 0.603 | 0.769 | 2570 | 0.224 | 0.194 | 0.542 | 24.3 | 0.0476 |
| 5000 | 0.549 | 0.661 | 2570 | 0.181 | 0.208 | 0.522 | 25.3 | 0.0470 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 49.5 | 0.309 | 0.391 | 0.300 | 0.0521 | 0.182 | 4.51 | 4.39 |
| 1 | 25.2 | 0.338 | 0.456 | 0.206 | 0.0134 | 0.126 | 4.46 | 3.66 |
| 2 | 22.4 | 0.410 | 0.437 | 0.153 | 0.00878 | 0.584 | 4.21 | 3.51 |
| 3 | 25.6 | 0.469 | 0.375 | 0.156 | 0.00825 | 0.553 | 4.30 | 3.46 |
| 4 | 30.8 | 0.427 | 0.316 | 0.257 | 0.0139 | 0.284 | 4.09 | 3.41 |
| 5 | 37.2 | 0.558 | 0.287 | 0.155 | 0.00888 | 0.339 | 4.14 | 3.46 |
| 6 | 33.4 | 0.715 | 0.165 | 0.120 | 0.0156 | 0.241 | 3.82 | 3.36 |
| 7 | 34.6 | 0.467 | 0.273 | 0.260 | 0.0126 | 0.250 | 3.87 | 3.39 |
| 8 | 51.0 | 0.534 | 0.228 | 0.238 | 0.0158 | 0.193 | 3.89 | 3.44 |
| 9 | 56.8 | 0.604 | 0.174 | 0.222 | 0.0160 | 0.152 | 3.87 | 3.44 |
| 10 | 48.4 | 0.665 | 0.204 | 0.130 | 0.0172 | 0.197 | 3.86 | 3.48 |
| 11 | 46.5 | 0.641 | 0.187 | 0.172 | 0.0175 | 0.202 | 3.86 | 3.50 |
| 12 | 49.4 | 0.638 | 0.184 | 0.178 | 0.0206 | 0.192 | 3.89 | 3.50 |
| 13 | 48.9 | 0.622 | 0.178 | 0.200 | 0.0189 | 0.192 | 3.85 | 3.51 |
| 14 | 47.6 | 0.612 | 0.175 | 0.212 | 0.0191 | 0.186 | 3.83 | 3.51 |
| 15 | 47.1 | 0.623 | 0.184 | 0.193 | 0.0223 | 0.181 | 3.90 | 3.50 |
| 16 | 43.3 | 0.586 | 0.194 | 0.220 | 0.0201 | 0.181 | 3.90 | 3.50 |
| 17 | 42.5 | 0.591 | 0.200 | 0.210 | 0.0203 | 0.185 | 3.95 | 3.51 |
| 18 | 43.3 | 0.615 | 0.195 | 0.190 | 0.0213 | 0.169 | 3.85 | 3.51 |
| 19 | 44.1 | 0.695 | 0.196 | 0.109 | 0.0200 | 0.174 | 3.95 | 3.52 |
| 20 | 46.1 | 0.636 | 0.187 | 0.177 | 0.0185 | 0.159 | 3.88 | 3.52 |
| 21 | 50.9 | 0.665 | 0.171 | 0.164 | 0.0208 | 0.157 | 3.94 | 3.55 |
| 22 | 58.2 | 0.706 | 0.155 | 0.138 | 0.0172 | 0.150 | 4.01 | 3.57 |
| 23 | 60.7 | 0.758 | 0.148 | 0.0934 | 0.0178 | 0.143 | 4.01 | 3.61 |
| 24 | 67.0 | 0.775 | 0.127 | 0.0979 | 0.0205 | 0.143 | 4.02 | 3.64 |
| 25 | 75.8 | 0.748 | 0.104 | 0.148 | 0.0221 | 0.143 | 4.01 | 3.67 |
| 26 | 83.1 | 0.742 | 0.0909 | 0.167 | 0.0225 | 0.149 | 4.04 | 3.73 |
| 27 | 91.2 | 0.767 | 0.0733 | 0.160 | 0.0209 | 0.161 | 4.04 | 3.76 |
| 28 | 84.7 | 0.761 | 0.0629 | 0.176 | 0.0172 | 0.157 | 4.06 | 3.80 |
| 29 | 102 | 0.775 | 0.0559 | 0.169 | 0.0201 | 0.176 | 4.10 | 3.83 |
| 30 | 91.4 | 0.726 | 0.0448 | 0.229 | 0.0164 | 0.170 | 4.11 | 3.85 |
| 31 | 94.3 | 0.719 | 0.0402 | 0.241 | 0.0159 | 0.172 | 4.12 | 3.86 |
| 32 | 97.8 | 0.687 | 0.0329 | 0.280 | 0.0153 | 0.176 | 4.14 | 3.88 |
| 33 | 95.1 | 0.683 | 0.0275 | 0.289 | 0.0151 | 0.175 | 4.19 | 3.89 |
| 34 | 86.1 | 0.691 | 0.0273 | 0.282 | 0.0112 | 0.169 | 4.21 | 3.92 |
| 35 | 85.4 | 0.618 | 0.0222 | 0.360 | 0.0180 | 0.171 | 4.12 | 3.95 |
| 36 | 85.1 | 0.653 | 0.0231 | 0.324 | 0.0155 | 0.176 | 4.21 | 3.97 |
| 37 | 111 | 0.596 | 0.0175 | 0.387 | 0.0182 | 0.222 | 4.09 | 3.99 |
| 38 | 134 | 0.453 | 0.00934 | 0.538 | 0.0386 | 0.286 | 3.76 | 3.97 |
| 39 | 142 | 0.646 | 0.00420 | 0.350 | 0.0518 | 0.316 | 2.68 | 3.81 |

## h. Anomalies

- the probe took 3260 of 14900 seconds, over the 10% allowed
