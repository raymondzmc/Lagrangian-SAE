# Digest: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0

## a. Header

- run: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0
- parent: none
- git commit: 1d3aa1f499
- model: Qwen/Qwen3-8B; K = 2304 neurons per token; seed 0; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: not stated
- config diff from the parent:
  - (no parent)

## b. Hypothesis and predictions

**Hypothesis: il8-joint-cut-track-bw0.5-thr0.005-fresh-b1-corr3e-05-clip10-K2304-s0**

The method with its cut-off tracked on Qwen3-8B, 64 a layer, **seed 0**, 20,000 contexts, in the stable recipe (every
update's gradient norm clipped at 10, the frozen model in half precision, Adam's fused step, the lean probe, the
sliced gradients; the correction at 3e-5). Plan: `plans/archive/2026-12-08-large-models.md`.

**Why this cell.** It is the one run of the method that collapsed
(`il8-joint-cut-bw0.5-thr0.005-fresh-b1-corr3e-05-K2304-s0`, the cluster, 5 Dec: the count reached 6.41 times K, the
multiplier 192, the thresholds 3.64 times the cut-off; the mask ended at 0.46 of its budget and scored 1.1149 against
top-k's 0.7197). Its log has both failures named since: the count's overshoot from the first updates, and at steps
395 to 407 gradients of norm 658 and 1,803 (median about 6), after which the training KL was above 3 nats for 1,900
steps. The report of 8 Dec says that whether tracking prevents this collapse is not known, because seed 0 was not
run again. The same seed gives the same batches in the same order, so this run meets the same updates with the
cut-off tracked and the clip on. It is the last run the credit allows; it was chosen over a third arm at 128 a layer
on seed 42 because it is the result least predictable from what is already measured.

It replaces the tracked cut-off's run at 128 a layer on seed 42 as this machine's second job: that run was lost when
its host restarted the container 58 s after its last training step (its training log is kept), and a second run of
(cut here; the rest is in hypothesis.md)

## c. Health flags

- reached the count: yes (active_count 2283 against K 2304, -0.9%)
- NaN or spike: yes (0 non-finite values, 16 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.69% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.610 against train_kl_window_mean 0.647 over the last 10% of steps (-5.9%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.648 | - | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.605 | - | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.609 | - | - | - |
| active_count, final step (neurons per token; nearer K is better) | 2283 | - | - | - |
| trained numbers (count) | 1208549376 | - | - | - |
| training steps (count) | 5000 | - | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 180: spike: one training batch at 2.99 nats against a mean of 1.04 before it
- step 1200: output_share_from_bypass at 90% of its final value
- step 2050: bypass matrix at 90% of its final norm
- step 2100: re-mixing matrix at 90% of its final change
- step 2300: selection numbers at 90% of their final movement
- step 2950: spike: one training batch at 2.62 nats against a mean of 0.774 before it
- step 3650: spike: one training batch at 2.95 nats against a mean of 0.717 before it
- step 4850: active_count within 1% of K from here on
- step 4900: best validation_kl on the probe batch: 0.594 nats
- step 5000: multiplier within 1% of its final value (0.139) from here on
- step 5000: kept set never stops changing (final rate 0.334 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 6.02 | - | 2100 | - | 0 | 0.509 | 0 | 0 |
| 10 | 5.33 | 5.57 | 3550 | 0.816 | 0.000599 | 0.552 | 0.174 | 0.00377 |
| 20 | 2.63 | 3.91 | 3130 | 1.26 | 0.00202 | 0.595 | 0.494 | 0.00877 |
| 40 | 1.10 | 1.24 | 2420 | 1.51 | 0.00836 | 0.705 | 1.34 | 0.0174 |
| 60 | 0.981 | 1.11 | 2230 | 1.52 | 0.0174 | 0.697 | 2.32 | 0.0220 |
| 120 | 0.973 | 1.12 | 2210 | 1.25 | 0.0356 | 0.703 | 5.36 | 0.0315 |
| 220 | 0.986 | 1.26 | 2110 | 0.669 | 0.0536 | 0.685 | 8.59 | 0.0374 |
| 420 | 0.832 | 0.975 | 2260 | 0.171 | 0.0752 | 0.668 | 12.3 | 0.0411 |
| 800 | 0.839 | 0.947 | 2190 | 0.209 | 0.106 | 0.630 | 17.0 | 0.0458 |
| 1450 | 0.811 | 0.903 | 2300 | 0.185 | 0.139 | 0.588 | 22.0 | 0.0522 |
| 2700 | 0.686 | 0.749 | 2300 | 0.173 | 0.169 | 0.561 | 26.5 | 0.0560 |
| 5000 | 0.609 | 0.650 | 2280 | 0.139 | 0.181 | 0.540 | 27.6 | 0.0558 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 47.4 | 0.305 | 0.427 | 0.268 | 0.138 | 0.139 | 4.19 | 4.13 |
| 1 | 29.3 | 0.330 | 0.420 | 0.250 | 0.0358 | 0.148 | 4.37 | 3.56 |
| 2 | 32.3 | 0.457 | 0.375 | 0.168 | 0.0300 | 0.128 | 4.25 | 3.54 |
| 3 | 36.0 | 0.519 | 0.328 | 0.153 | 0.0311 | 0.194 | 4.42 | 3.59 |
| 4 | 43.4 | 0.429 | 0.273 | 0.297 | 0.0443 | 0.203 | 4.52 | 3.72 |
| 5 | 62.5 | 0.500 | 0.233 | 0.266 | 0.0357 | 0.163 | 4.57 | 3.79 |
| 6 | 52.6 | 0.545 | 0.226 | 0.229 | 0.0559 | 0.169 | 4.42 | 3.83 |
| 7 | 48.7 | 0.606 | 0.250 | 0.144 | 0.0299 | 0.189 | 4.49 | 3.90 |
| 8 | 49.6 | 0.648 | 0.228 | 0.125 | 0.0408 | 0.181 | 4.51 | 3.94 |
| 9 | 48.6 | 0.634 | 0.226 | 0.140 | 0.0339 | 0.191 | 4.53 | 3.95 |
| 10 | 46.3 | 0.619 | 0.224 | 0.158 | 0.0396 | 0.195 | 4.56 | 3.95 |
| 11 | 44.3 | 0.599 | 0.233 | 0.168 | 0.0421 | 0.201 | 4.54 | 3.95 |
| 12 | 44.8 | 0.602 | 0.219 | 0.178 | 0.0414 | 0.189 | 4.55 | 3.95 |
| 13 | 45.5 | 0.611 | 0.237 | 0.152 | 0.0369 | 0.182 | 4.65 | 3.95 |
| 14 | 43.1 | 0.615 | 0.239 | 0.145 | 0.0350 | 0.197 | 4.66 | 3.96 |
| 15 | 42.2 | 0.626 | 0.251 | 0.122 | 0.0352 | 0.200 | 4.68 | 3.96 |
| 16 | 42.1 | 0.577 | 0.225 | 0.198 | 0.0301 | 0.209 | 4.68 | 3.98 |
| 17 | 43.2 | 0.606 | 0.247 | 0.147 | 0.0318 | 0.192 | 4.64 | 4.01 |
| 18 | 49.4 | 0.651 | 0.239 | 0.110 | 0.0303 | 0.166 | 4.54 | 4.03 |
| 19 | 57.6 | 0.624 | 0.196 | 0.179 | 0.0284 | 0.145 | 4.57 | 4.06 |
| 20 | 55.6 | 0.681 | 0.199 | 0.120 | 0.0298 | 0.146 | 4.72 | 4.09 |
| 21 | 63.1 | 0.738 | 0.181 | 0.0810 | 0.0314 | 0.145 | 4.69 | 4.13 |
| 22 | 78.9 | 0.741 | 0.136 | 0.123 | 0.0372 | 0.154 | 4.70 | 4.22 |
| 23 | 79.9 | 0.726 | 0.104 | 0.170 | 0.0366 | 0.157 | 4.74 | 4.29 |
| 24 | 77.5 | 0.694 | 0.0827 | 0.223 | 0.0281 | 0.157 | 4.72 | 4.34 |
| 25 | 83.2 | 0.746 | 0.0774 | 0.177 | 0.0253 | 0.165 | 4.79 | 4.37 |
| 26 | 77.9 | 0.730 | 0.0676 | 0.203 | 0.0248 | 0.159 | 4.82 | 4.41 |
| 27 | 82.9 | 0.740 | 0.0604 | 0.199 | 0.0275 | 0.164 | 4.84 | 4.44 |
| 28 | 89.0 | 0.725 | 0.0480 | 0.227 | 0.0261 | 0.183 | 4.86 | 4.47 |
| 29 | 77.0 | 0.685 | 0.0398 | 0.275 | 0.0238 | 0.170 | 4.86 | 4.50 |
| 30 | 78.6 | 0.641 | 0.0328 | 0.327 | 0.0256 | 0.179 | 4.89 | 4.53 |
| 31 | 80.8 | 0.642 | 0.0290 | 0.329 | 0.0354 | 0.183 | 4.90 | 4.56 |
| 32 | 87.9 | 0.683 | 0.0281 | 0.289 | 0.0293 | 0.190 | 4.93 | 4.63 |
| 33 | 99.2 | 0.622 | 0.0227 | 0.355 | 0.0254 | 0.215 | 4.79 | 4.66 |
| 34 | 122 | 0.368 | 0.0130 | 0.619 | 0.0425 | 0.251 | 4.54 | 4.58 |
| 35 | 140 | 0.574 | 0.00606 | 0.420 | 0.0473 | 0.311 | 3.31 | 4.43 |

## h. Anomalies

- the probe took 1860 of 7800 seconds, over the 10% allowed
