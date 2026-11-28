# Digest: il06-joint-fresh-b1-lr3e-05-K1792-s42

## a. Header

- run: il06-joint-fresh-b1-lr3e-05-K1792-s42
- parent: il06-joint-lr0.0001-K1792-s42
- git commit: e9d7dbbb69
- model: Qwen/Qwen3-0.6B; K = 1792 neurons per token; seed 42; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: the joint arm (thresholds at 0.1, the multiplier) at 64 a layer on the extended token file, 1 times 40,000 contexts, each read once; the correction at 3e-05
- config diff from the parent:
  - data.token_file: data/tokens/openwebtext-qwen2.5-c256-s42.npy -> data/tokens/openwebtext-qwen2.5-c256-s42-300k.npy
  - data.token_sha256: c3c191d91e59a380ec31da060886f7398999493a5ec94f70aaeaa7373... -> f21781738535a4d22329ace6549e365e762fba0327e0ca7fbb9e641c5...
  - data.train_more: (absent) -> [43000, 300000]
  - trainable.correction_lr: 0.0001 -> 3e-05

## b. Hypothesis and predictions

**Hypothesis**

Part B4: the joint arm's learning curve beside the baseline's at the same rate and budget. At 5,000 steps on the old text it led the baseline by 12.7% at 1e-4.

**Predictions**

- compare with il06-topk-rcorr-fresh-b1-lr3e-05-K1792-s42 at matched tokens along the run and at its end
- the lead at the end of the run: if it shrinks as the budget grows, the 5,000-step ordering was partly the baseline's slower start; if it holds, the selection is worth it at convergence
- the count ends within 1% of K; validation not above training by more than 2%
- its final slope beside the baseline's: at 5,000 steps it was -1.5% against -2.9%

## c. Health flags

- reached the count: yes (active_count 1791 against K 1792, -0.1%)
- NaN or spike: yes (0 non-finite values, 1 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -3.11% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.412 against train_kl_window_mean 0.415 over the last 10% of steps (-0.7%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.416 | 0.468 [-11.0%] | 0.989 [-57.9%] | 0.379 [+9.8%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.406 | 0.456 [-11.0%] | 0.961 [-57.8%] | 0.363 [+11.7%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.406 | 0.456 [-11.0%] | 0.957 [-57.6%] | 0.362 [+12.2%] |
| active_count, final step (neurons per token; nearer K is better) | 1791 | 1792 | 1763 | 1782 |
| trained numbers (count) | 58834944 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 360: spike: one training batch at 1.43 nats against a mean of 0.713 before it
- step 1900: selection numbers at 90% of their final movement
- step 2250: output_share_from_bypass at 90% of its final value
- step 2700: re-mixing matrix at 90% of its final change
- step 2850: bypass matrix at 90% of its final norm
- step 3300: correction_update_to_weight_ratio under 1e-4 from here on
- step 4950: active_count within 1% of K from here on
- step 5000: best validation_kl on the probe batch: 0.406 nats
- step 5000: multiplier within 1% of its final value (0.127) from here on
- step 5000: kept set never stops changing (final rate 0.236 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | multiplier | selection_movement_from_start | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|---|---|
| 0 | 5.43 | - | 2240 | - | 0 | 0.200 | 0 | 0 |
| 10 | 4.33 | 4.19 | 3480 | 0.800 | 0.00557 | 0.189 | 0.0602 | 0.00179 |
| 20 | 3.38 | 3.31 | 4390 | 2.65 | 0.0181 | 0.191 | 0.160 | 0.00408 |
| 40 | 1.99 | 1.85 | 3130 | 3.82 | 0.0841 | 0.242 | 0.356 | 0.00846 |
| 60 | 1.25 | 1.37 | 2270 | 4.33 | 0.191 | 0.293 | 0.542 | 0.0123 |
| 120 | 0.947 | 0.970 | 1700 | 4.05 | 0.376 | 0.334 | 1.02 | 0.0182 |
| 220 | 0.780 | 0.795 | 1710 | 3.48 | 0.435 | 0.352 | 1.51 | 0.0211 |
| 420 | 0.684 | 0.679 | 1700 | 2.56 | 0.520 | 0.372 | 2.22 | 0.0237 |
| 800 | 0.570 | 0.597 | 1730 | 1.12 | 0.623 | 0.390 | 3.20 | 0.0273 |
| 1450 | 0.516 | 0.524 | 1760 | 0.271 | 0.736 | 0.396 | 4.42 | 0.0316 |
| 2700 | 0.445 | 0.467 | 1760 | 0.207 | 0.849 | 0.405 | 5.80 | 0.0367 |
| 5000 | 0.406 | 0.421 | 1790 | 0.127 | 0.876 | 0.417 | 6.43 | 0.0390 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); multiplier (nats per neuron); selection_movement_from_start (ratio); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | selection_movement_from_start | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|---|
| 0 | 50.9 | 0.576 | 0.164 | 0.260 | 0.0776 | 0.368 | 0.590 | 0.545 |
| 1 | 35.3 | 0.440 | 0.182 | 0.379 | 0.0666 | 0.609 | 0.802 | 0.786 |
| 2 | 29.6 | 0.453 | 0.200 | 0.347 | 0.0704 | 0.609 | 0.911 | 0.921 |
| 3 | 26.1 | 0.524 | 0.165 | 0.311 | 0.0694 | 0.700 | 1.03 | 0.975 |
| 4 | 27.2 | 0.612 | 0.163 | 0.225 | 0.0604 | 0.699 | 1.12 | 0.970 |
| 5 | 33.5 | 0.614 | 0.174 | 0.212 | 0.0577 | 0.614 | 1.07 | 0.950 |
| 6 | 34.6 | 0.677 | 0.170 | 0.153 | 0.0553 | 0.612 | 1.14 | 0.976 |
| 7 | 30.1 | 0.652 | 0.161 | 0.187 | 0.0401 | 0.620 | 1.08 | 1.00 |
| 8 | 29.0 | 0.642 | 0.168 | 0.190 | 0.0349 | 0.569 | 1.09 | 0.996 |
| 9 | 29.7 | 0.606 | 0.157 | 0.237 | 0.0348 | 0.545 | 1.05 | 1.04 |
| 10 | 39.4 | 0.543 | 0.137 | 0.319 | 0.0328 | 0.577 | 1.03 | 1.10 |
| 11 | 31.5 | 0.584 | 0.167 | 0.249 | 0.0309 | 0.574 | 1.02 | 1.11 |
| 12 | 31.2 | 0.577 | 0.169 | 0.254 | 0.0282 | 0.567 | 0.990 | 1.12 |
| 13 | 28.9 | 0.589 | 0.162 | 0.249 | 0.0236 | 0.579 | 0.997 | 1.15 |
| 14 | 36.2 | 0.611 | 0.152 | 0.237 | 0.0250 | 0.618 | 1.04 | 1.17 |
| 15 | 40.6 | 0.574 | 0.144 | 0.282 | 0.0283 | 0.645 | 1.13 | 1.27 |
| 16 | 114 | 0.729 | 0.0851 | 0.186 | 0.0301 | 0.685 | 1.31 | 1.33 |
| 17 | 70.3 | 0.693 | 0.0747 | 0.232 | 0.0239 | 0.784 | 1.46 | 1.35 |
| 18 | 89.3 | 0.699 | 0.0725 | 0.229 | 0.0230 | 0.935 | 1.52 | 1.50 |
| 19 | 120 | 0.705 | 0.0522 | 0.243 | 0.0248 | 1.00 | 1.49 | 1.58 |
| 20 | 113 | 0.665 | 0.0441 | 0.291 | 0.0213 | 1.18 | 1.56 | 1.62 |
| 21 | 115 | 0.642 | 0.0298 | 0.328 | 0.0166 | 1.58 | 1.54 | 1.63 |
| 22 | 91.5 | 0.597 | 0.0261 | 0.376 | 0.0130 | 2.03 | 1.51 | 1.63 |
| 23 | 85.6 | 0.619 | 0.0240 | 0.357 | 0.0108 | 2.53 | 1.50 | 1.60 |
| 24 | 87.8 | 0.560 | 0.0188 | 0.421 | 0.0110 | 2.64 | 1.43 | 1.61 |
| 25 | 109 | 0.581 | 0.0177 | 0.401 | 0.0103 | 2.46 | 1.44 | 1.64 |
| 26 | 150 | 0.603 | 0.0141 | 0.383 | 0.0135 | 2.16 | 1.43 | 1.69 |
| 27 | 110 | 0.373 | 0.00567 | 0.621 | 0.0150 | 2.67 | 1.00 | 1.74 |

## h. Anomalies

- selection gradient is near noise at the end: half-batch sign agreement 0.504
