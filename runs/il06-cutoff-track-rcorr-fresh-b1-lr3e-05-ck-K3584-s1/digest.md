# Digest: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s1

## a. Header

- run: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-ck-K3584-s1
- parent: il06-cutoff-track-rcorr-fresh-b1-lr3e-05-K3584-s1
- git commit: 64e0d027ed
- model: Qwen/Qwen3-0.6B; K = 3584 neurons per token; seed 1; 5000 steps; mask kind threshold; correction recon_skip
- change from the parent: nothing; the same run again so that its trained weights are kept (the first was collected without its checkpoint)
- config diff from the parent:
  - (identical apart from names and logging)

## b. Hypothesis and predictions

**Hypothesis**

A repeat for its checkpoint. Nothing in this arm draws random numbers, so only the GPU differs from the first run.

**Predictions**

- test and validation KL within 1% of the first run on Qwen3-0.6B, within 5% on Qwen3-1.7B (its data-order noise; GPU differences can grow through its spikes)

## c. Health flags

- reached the count: yes (active_count 3559 against K 3584, -0.7%)
- NaN or spike: no (0 non-finite values, 0 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -1.71% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.296 against train_kl_window_mean 0.308 over the last 10% of steps (-4.0%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.306 | 0.306 [+0.0%] | - | - |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.295 | 0.295 [+0.0%] | - | - |
| probe validation_kl at own count, final step (nats; lower is better) | 0.295 | 0.295 [+0.0%] | - | - |
| active_count, final step (neurons per token; nearer K is better) | 3559 | 3559 | - | - |
| trained numbers (count) | 58748928 | 58748928 | - | - |
| training steps (count) | 5000 | 5000 | - | - |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 2250: output_share_from_bypass at 90% of its final value
- step 2500: re-mixing matrix at 90% of its final change
- step 2650: bypass matrix at 90% of its final norm
- step 3350: correction_update_to_weight_ratio under 1e-4 from here on
- step 4850: active_count within 1% of K from here on
- step 4950: best validation_kl on the probe batch: 0.291 nats
- step 5000: kept set never stops changing (final rate 0.212 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 1.93 | - | 3700 | 0.749 | 0 | 0 |
| 10 | 1.61 | 1.40 | 3850 | 0.748 | 0.0491 | 0.00108 |
| 20 | 0.944 | 1.10 | 3860 | 0.761 | 0.148 | 0.00318 |
| 40 | 0.754 | 0.788 | 3640 | 0.767 | 0.337 | 0.00681 |
| 60 | 0.649 | 0.684 | 3610 | 0.769 | 0.504 | 0.00946 |
| 120 | 0.546 | 0.554 | 3530 | 0.772 | 1.02 | 0.0143 |
| 220 | 0.483 | 0.502 | 3570 | 0.771 | 1.59 | 0.0176 |
| 420 | 0.436 | 0.466 | 3540 | 0.771 | 2.40 | 0.0212 |
| 800 | 0.383 | 0.405 | 3580 | 0.771 | 3.49 | 0.0256 |
| 1450 | 0.362 | 0.385 | 3550 | 0.770 | 4.75 | 0.0306 |
| 2700 | 0.325 | 0.324 | 3560 | 0.766 | 6.03 | 0.0354 |
| 5000 | 0.295 | 0.312 | 3560 | 0.762 | 6.55 | 0.0377 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 129 | 0.604 | 0.153 | 0.243 | 0.0558 | 0.713 | 0.623 |
| 1 | 132 | 0.497 | 0.163 | 0.340 | 0.0452 | 0.965 | 0.890 |
| 2 | 131 | 0.518 | 0.169 | 0.313 | 0.0517 | 1.09 | 1.01 |
| 3 | 132 | 0.585 | 0.147 | 0.268 | 0.0448 | 1.13 | 1.05 |
| 4 | 131 | 0.650 | 0.155 | 0.196 | 0.0456 | 1.18 | 1.06 |
| 5 | 128 | 0.666 | 0.156 | 0.177 | 0.0413 | 1.14 | 1.06 |
| 6 | 127 | 0.720 | 0.152 | 0.128 | 0.0412 | 1.21 | 1.10 |
| 7 | 125 | 0.707 | 0.142 | 0.151 | 0.0311 | 1.18 | 1.12 |
| 8 | 125 | 0.704 | 0.144 | 0.152 | 0.0250 | 1.23 | 1.13 |
| 9 | 124 | 0.680 | 0.131 | 0.189 | 0.0231 | 1.18 | 1.14 |
| 10 | 124 | 0.618 | 0.122 | 0.260 | 0.0239 | 1.17 | 1.17 |
| 11 | 125 | 0.694 | 0.123 | 0.183 | 0.0206 | 1.17 | 1.18 |
| 12 | 123 | 0.679 | 0.124 | 0.197 | 0.0195 | 1.19 | 1.19 |
| 13 | 126 | 0.690 | 0.123 | 0.186 | 0.0161 | 1.21 | 1.22 |
| 14 | 127 | 0.695 | 0.119 | 0.186 | 0.0164 | 1.21 | 1.24 |
| 15 | 127 | 0.651 | 0.115 | 0.234 | 0.0189 | 1.26 | 1.30 |
| 16 | 128 | 0.737 | 0.0845 | 0.179 | 0.0270 | 1.29 | 1.39 |
| 17 | 127 | 0.711 | 0.0742 | 0.215 | 0.0168 | 1.45 | 1.42 |
| 18 | 127 | 0.716 | 0.0694 | 0.215 | 0.0189 | 1.43 | 1.49 |
| 19 | 128 | 0.708 | 0.0512 | 0.241 | 0.0240 | 1.41 | 1.54 |
| 20 | 126 | 0.665 | 0.0417 | 0.293 | 0.0182 | 1.40 | 1.58 |
| 21 | 126 | 0.639 | 0.0300 | 0.331 | 0.0148 | 1.39 | 1.58 |
| 22 | 126 | 0.596 | 0.0254 | 0.378 | 0.0101 | 1.38 | 1.56 |
| 23 | 124 | 0.626 | 0.0237 | 0.351 | 0.00792 | 1.39 | 1.53 |
| 24 | 126 | 0.569 | 0.0183 | 0.413 | 0.00757 | 1.35 | 1.52 |
| 25 | 127 | 0.595 | 0.0181 | 0.387 | 0.00846 | 1.36 | 1.54 |
| 26 | 130 | 0.608 | 0.0148 | 0.377 | 0.0144 | 1.34 | 1.57 |
| 27 | 131 | 0.386 | 0.00496 | 0.609 | 0.0116 | 0.970 | 1.52 |

## h. Anomalies

- none flagged
