# Digest: il06-topk-rcorr-K4312-s42

## a. Header

- run: il06-topk-rcorr-K4312-s42
- parent: nq06-topk-uniform+rcorr-lr0.0001-K4312-s42
- git commit: 2ae144e280
- model: Qwen/Qwen3-0.6B; K = 4312 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: the tuned baseline of 26 Nov run again with the probe on; nothing else changes
- config diff from the parent:
  - trainable.init_correction: (absent) -> False

## b. Hypothesis and predictions

**Hypothesis**

Reference run at 5%: uniform top-k with the trained correction. It should reproduce the run of 26 Nov and show how fast the correction fits and how much of each layer's output the bypass carries (explanation B of round 1).

**Predictions**

- validation KL at exactly K within 2% of the run of 26 Nov (same config and seed)
- correction_recon_change_from_start and correction_skip_norm reach 90% of their final value before step 2500
- output_share_from_bypass is higher at 1% and 5% than at 30% (B); if it is under 0.2 at 5%, B is weakened
- still improving at the end: no (if yes, every arm is under-trained and round 2 must lengthen all of them)

## c. Health flags

- reached the count: yes (active_count 4312 against K 4312, +0.0%)
- NaN or spike: yes (0 non-finite values, 10 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.51% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.299 against train_kl_window_mean 0.311 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.309 | 0.309 [+0.0%] | 0.611 [-49.4%] | 0.294 (at its own count, 400 contexts) [+5.2%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.294 | 0.294 [+0.0%] | 0.590 [-50.1%] | - [-] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.294 | 0.294 [+0.0%] | 0.600 [-50.9%] | - [-] |
| active_count, final step (neurons per token; nearer K is better) | 4312 | 4312 | 4232 | - |
| trained numbers (count) | 58748928 | 58748928 | 86016 | - |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 470: spike: one training batch at 1.47 nats against a mean of 0.512 before it
- step 1950: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 2350: spike: one training batch at 1.43 nats against a mean of 0.407 before it
- step 2650: spike: one training batch at 1.46 nats against a mean of 0.385 before it
- step 4850: correction_update_to_weight_ratio under 1e-4 from here on
- step 5000: best validation_kl on the probe batch: 0.294 nats
- step 5000: kept set never stops changing (final rate 0.197 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.64 | - | 4310 | 1.00 | 0 | 0 |
| 10 | 1.03 | 1.14 | 4310 | 1.00 | 0.152 | 0.00305 |
| 20 | 0.755 | 0.847 | 4310 | 1.00 | 0.373 | 0.00688 |
| 40 | 0.582 | 0.639 | 4310 | 1.00 | 0.799 | 0.0121 |
| 60 | 0.531 | 0.594 | 4310 | 1.00 | 1.22 | 0.0150 |
| 120 | 0.491 | 0.503 | 4310 | 1.00 | 2.80 | 0.0215 |
| 220 | 0.462 | 0.481 | 4310 | 1.00 | 4.65 | 0.0273 |
| 420 | 0.508 | 0.457 | 4310 | 1.00 | 7.22 | 0.0350 |
| 800 | 0.463 | 0.452 | 4310 | 1.00 | 10.6 | 0.0440 |
| 1450 | 0.435 | 0.420 | 4310 | 1.00 | 13.9 | 0.0521 |
| 2700 | 0.375 | 0.400 | 4310 | 1.00 | 16.8 | 0.0595 |
| 5000 | 0.294 | 0.317 | 4310 | 1.00 | 17.6 | 0.0615 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 154 | 0.484 | 0.327 | 0.190 | 0.0990 | 2.71 | 2.15 |
| 1 | 154 | 0.469 | 0.284 | 0.247 | 0.0684 | 3.15 | 2.41 |
| 2 | 154 | 0.743 | 0.153 | 0.105 | 0.0657 | 3.34 | 2.63 |
| 3 | 154 | 0.557 | 0.252 | 0.191 | 0.0604 | 3.32 | 2.73 |
| 4 | 154 | 0.609 | 0.253 | 0.138 | 0.0578 | 3.27 | 2.80 |
| 5 | 154 | 0.615 | 0.252 | 0.133 | 0.0529 | 3.30 | 2.77 |
| 6 | 154 | 0.663 | 0.241 | 0.0959 | 0.0454 | 3.45 | 2.85 |
| 7 | 154 | 0.653 | 0.228 | 0.119 | 0.0317 | 3.43 | 2.88 |
| 8 | 154 | 0.655 | 0.226 | 0.120 | 0.0284 | 3.47 | 2.87 |
| 9 | 154 | 0.645 | 0.206 | 0.148 | 0.0265 | 3.27 | 2.90 |
| 10 | 154 | 0.603 | 0.190 | 0.207 | 0.0293 | 3.26 | 2.93 |
| 11 | 154 | 0.668 | 0.188 | 0.144 | 0.0216 | 3.31 | 2.93 |
| 12 | 154 | 0.662 | 0.183 | 0.155 | 0.0204 | 3.33 | 2.95 |
| 13 | 154 | 0.668 | 0.186 | 0.146 | 0.0175 | 3.36 | 2.99 |
| 14 | 154 | 0.680 | 0.172 | 0.148 | 0.0187 | 3.33 | 3.04 |
| 15 | 154 | 0.648 | 0.159 | 0.193 | 0.0226 | 3.33 | 3.15 |
| 16 | 154 | 0.726 | 0.120 | 0.154 | 0.0279 | 3.16 | 3.28 |
| 17 | 154 | 0.718 | 0.106 | 0.176 | 0.0197 | 3.39 | 3.31 |
| 18 | 154 | 0.725 | 0.0954 | 0.180 | 0.0191 | 3.40 | 3.41 |
| 19 | 154 | 0.722 | 0.0742 | 0.204 | 0.0240 | 3.32 | 3.52 |
| 20 | 154 | 0.693 | 0.0616 | 0.245 | 0.0187 | 3.31 | 3.57 |
| 21 | 154 | 0.676 | 0.0439 | 0.280 | 0.0165 | 3.29 | 3.57 |
| 22 | 154 | 0.636 | 0.0389 | 0.326 | 0.0117 | 3.40 | 3.53 |
| 23 | 154 | 0.654 | 0.0368 | 0.309 | 0.0118 | 3.54 | 3.54 |
| 24 | 154 | 0.599 | 0.0290 | 0.372 | 0.0123 | 3.59 | 3.60 |
| 25 | 154 | 0.624 | 0.0310 | 0.345 | 0.0158 | 3.67 | 3.73 |
| 26 | 154 | 0.626 | 0.0288 | 0.346 | 0.0248 | 3.47 | 3.85 |
| 27 | 154 | 0.429 | 0.0118 | 0.559 | 0.0351 | 2.73 | 3.66 |

## h. Anomalies

- none flagged
