# Digest: il06-split-cont-lr0.01-K1792-s42

## a. Header

- run: il06-split-cont-lr0.01-K1792-s42
- parent: il06-topk-rcorr-cont-K1792-s42
- git commit: 360197d4ec
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind topk_scaled; correction recon_skip
- change from the parent: the split of K across layers is learned (one shift a layer at rate 0.01, the multiplier holding the total) from the same start, on the same schedule and text
- config diff from the parent:
  - objective.terms: [] -> [{'count': 'active', 'target': 1792.0, 'sense': 'upper', ...
  - optim.lr: 1e-05 -> 0.01
  - trainable.correction_lr: None -> 1e-05
  - trainable.mask.bandwidth: (absent) -> 0.2
  - trainable.mask.kind: topk_layer -> topk_scaled
  - trainable.mask.learn_scale: (absent) -> False
  - trainable.mask.learn_split: (absent) -> True
  - ... and 4 more keys

## b. Hypothesis and predictions

**Hypothesis**

Candidate D2 from the trained baseline: at step 0 it is the baseline exactly.

**Predictions**

- at step 0 identical to the continued baseline
- D2 works from a warm start: at least 4.3% below the continued baseline
- within 4.3% of it: the split cannot be learned once the correction has settled around uniform counts

## c. Health flags

- reached the count: yes (active_count 1792 against K 1792, +0.0%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: no (validation_kl changes by +0.42% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.374 against train_kl_window_mean 0.381 over the last 10% of steps (-2.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.386 | 0.400 [-3.4%] | - | 0.430 [-10.3%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.374 | 0.385 [-2.8%] | - | 0.422 [-11.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.374 | 0.385 [-2.8%] | - | 0.422 [-11.4%] |
| active_count, final step (neurons per token; nearer K is better) | 1792 | 1792 | - | 1792 |
| trained numbers (count) | 58748956 | 58748928 | - | 58748928 |
| training steps (count) | 5000 | 5000 | - | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 0: re-mixing matrix at 90% of its final change
- step 0: bypass matrix at 90% of its final norm
- step 0: output_share_from_bypass at 90% of its final value
- step 650: selection numbers at 90% of their final movement
- step 2550: spike: one training batch at 0.951 nats against a mean of 0.390 before it
- step 4450: best validation_kl on the probe batch: 0.369 nats
- step 5000: multiplier within 1% of its final value (0.161) from here on
- step 5000: kept set never stops changing (final rate 0.247 per 100 steps)
- step 5000: correction never stops changing (final ratio 0.000102)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.422 | - | 1790 | - | 0 | 1.00 | 18.4 | 0.0701 |
| 10 | 0.424 | 0.413 | 1790 | 0.121 | 0.0448 | 0.999 | 18.4 | 0.0702 |
| 20 | 0.423 | 0.414 | 1790 | 0.0704 | 0.0909 | 0.987 | 18.4 | 0.0702 |
| 40 | 0.417 | 0.404 | 1790 | 0.111 | 0.165 | 0.941 | 18.4 | 0.0699 |
| 60 | 0.414 | 0.412 | 1790 | 0.111 | 0.209 | 0.891 | 18.4 | 0.0699 |
| 120 | 0.407 | 0.405 | 1790 | 0.128 | 0.253 | 0.774 | 18.4 | 0.0694 |
| 220 | 0.404 | 0.410 | 1790 | 0.148 | 0.269 | 0.679 | 18.4 | 0.0692 |
| 420 | 0.400 | 0.417 | 1790 | 0.172 | 0.279 | 0.626 | 18.4 | 0.0689 |
| 800 | 0.395 | 0.409 | 1790 | 0.165 | 0.297 | 0.597 | 18.5 | 0.0689 |
| 1450 | 0.387 | 0.399 | 1790 | 0.162 | 0.310 | 0.587 | 18.5 | 0.0688 |
| 2700 | 0.383 | 0.386 | 1790 | 0.163 | 0.316 | 0.578 | 18.6 | 0.0692 |
| 5000 | 0.374 | 0.391 | 1790 | 0.161 | 0.330 | 0.558 | 18.9 | 0.0697 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 36.0 | 0.450 | 0.344 | 0.206 | 0.101 | 0.225 | 2.66 | 2.07 |
| 1 | 21.0 | 0.402 | 0.314 | 0.284 | 0.111 | 0.376 | 2.97 | 2.33 |
| 2 | 24.0 | 0.425 | 0.322 | 0.253 | 0.0891 | 0.347 | 3.21 | 2.60 |
| 3 | 24.0 | 0.507 | 0.273 | 0.220 | 0.0790 | 0.439 | 3.31 | 2.71 |
| 4 | 25.0 | 0.572 | 0.269 | 0.159 | 0.0703 | 0.411 | 3.36 | 2.74 |
| 5 | 33.0 | 0.570 | 0.271 | 0.159 | 0.0613 | 0.319 | 3.36 | 2.69 |
| 6 | 35.0 | 0.623 | 0.265 | 0.112 | 0.0594 | 0.344 | 3.52 | 2.76 |
| 7 | 31.0 | 0.616 | 0.247 | 0.137 | 0.0437 | 0.443 | 3.46 | 2.79 |
| 8 | 31.0 | 0.609 | 0.250 | 0.141 | 0.0397 | 0.409 | 3.57 | 2.78 |
| 9 | 35.0 | 0.594 | 0.230 | 0.176 | 0.0362 | 0.324 | 3.38 | 2.82 |
| 10 | 37.0 | 0.537 | 0.213 | 0.251 | 0.0352 | 0.256 | 3.29 | 2.91 |
| 11 | 36.0 | 0.584 | 0.232 | 0.184 | 0.0328 | 0.237 | 3.38 | 2.96 |
| 12 | 34.0 | 0.574 | 0.229 | 0.196 | 0.0293 | 0.247 | 3.42 | 3.01 |
| 13 | 32.0 | 0.582 | 0.231 | 0.187 | 0.0261 | 0.282 | 3.47 | 3.11 |
| 14 | 39.0 | 0.600 | 0.216 | 0.185 | 0.0273 | 0.198 | 3.48 | 3.18 |
| 15 | 43.0 | 0.573 | 0.193 | 0.234 | 0.0320 | 0.194 | 3.47 | 3.33 |
| 16 | 77.0 | 0.663 | 0.148 | 0.189 | 0.0379 | 0.0917 | 3.45 | 3.55 |
| 17 | 64.0 | 0.679 | 0.119 | 0.202 | 0.0279 | 0.0128 | 3.78 | 3.63 |
| 18 | 84.0 | 0.684 | 0.111 | 0.205 | 0.0275 | 0.103 | 3.78 | 3.80 |
| 19 | 107 | 0.687 | 0.0871 | 0.226 | 0.0317 | 0.271 | 3.67 | 4.01 |
| 20 | 108 | 0.654 | 0.0737 | 0.272 | 0.0254 | 0.323 | 3.81 | 4.14 |
| 21 | 112 | 0.641 | 0.0544 | 0.305 | 0.0217 | 0.355 | 3.83 | 4.24 |
| 22 | 96.0 | 0.601 | 0.0480 | 0.351 | 0.0181 | 0.310 | 3.98 | 4.24 |
| 23 | 95.0 | 0.623 | 0.0458 | 0.331 | 0.0168 | 0.333 | 4.18 | 4.26 |
| 24 | 104 | 0.566 | 0.0362 | 0.398 | 0.0169 | 0.403 | 4.21 | 4.37 |
| 25 | 130 | 0.581 | 0.0384 | 0.381 | 0.0204 | 0.554 | 4.28 | 4.59 |
| 26 | 164 | 0.601 | 0.0340 | 0.365 | 0.0242 | 0.705 | 4.05 | 4.81 |
| 27 | 135 | 0.406 | 0.0147 | 0.580 | 0.0366 | 0.736 | 2.96 | 4.62 |

## h. Anomalies

- none flagged
