# Digest: il06-topk-jointalloc-rcorr-K25816-s42

## a. Header

- run: il06-topk-jointalloc-rcorr-K25816-s42
- parent: il06-topk-rcorr-K25816-s42
- git commit: d095a48872
- model: Qwen/Qwen3-0.6B; K = 25816 neurons per token; seed 42; 5000 steps; mask kind topk_layer; correction recon_skip
- change from the parent: K is split across layers as the joint run split it (il06-joint-K25816-s42: 415 to 1340 a layer) in place of 922 a layer
- config diff from the parent:
  - trainable.mask.k: [922, 922, 922, 922, 922, 922, 922, 922, 922, 922, 922, 9... -> [1223, 1133, 1284, 1318, 1332, 1348, 1289, 1191, 1094, 10...

## b. Hypothesis and predictions

**Hypothesis**

H: at 30% the joint arm ranks almost as top-k does, so its 28% lead should be its split of K across layers.

**Predictions**

- H true: within 5% of the joint run's 0.0632
- H false: nearer the uniform baseline's 0.0875; the lead is then the count varying by token or the choice of neurons
- single_layer_kl falls in the layers given more neurons

## c. Health flags

- reached the count: yes (active_count 25816 against K 25816, +0.0%)
- NaN or spike: yes (0 non-finite values, 5 of 139 windows with a spike)
- still improving at the end: yes (validation_kl changes by -2.61% of itself over the last 10% of steps)
- train-validation gap: validation_kl 0.0728 against train_kl_window_mean 0.0722 over the last 10% of steps (+0.8%)

## d. Key numbers

| quantity | this run | baseline | mask alone | previous best |
|---|---|---|---|---|
| validation KL at exactly K (nats; lower is better) | 0.0718 | 0.0875 [-17.9%] | 0.0793 [-9.4%] | 0.0632 [+13.6%] |
| probe validation_kl_at_exactly_k, final step (nats; lower is better) | 0.0722 | 0.0924 [-21.8%] | 0.0749 [-3.6%] | 0.0620 [+16.4%] |
| probe validation_kl at own count, final step (nats; lower is better) | 0.0722 | 0.0924 [-21.8%] | 0.0756 [-4.4%] | 0.0616 [+17.3%] |
| active_count, final step (neurons per token; nearer K is better) | 25816 | 25816 | 25674 | 25655 |
| trained numbers (count) | 58748928 | 58748928 | 86016 | 58834944 |
| training steps (count) | 5000 | 5000 | 5000 | 5000 |

Brackets: this run against that column, in percent (negative means this run is lower).
This run's validation number: at exactly K, 592 contexts.

## e. Timeline (fixed rules; step = optimiser steps taken)

- step 0: active_count within 1% of K from here on
- step 1250: correction_update_to_weight_ratio under 1e-4 from here on
- step 1600: spike: one training batch at 0.204 nats against a mean of 0.0798 before it
- step 1900: output_share_from_bypass at 90% of its final value
- step 2150: re-mixing matrix at 90% of its final change
- step 2250: bypass matrix at 90% of its final norm
- step 3750: spike: one training batch at 0.198 nats against a mean of 0.0744 before it
- step 4850: best validation_kl on the probe batch: 0.0709 nats
- step 4850: spike: one training batch at 0.187 nats against a mean of 0.0736 before it
- step 5000: kept set never stops changing (final rate 0.0991 per 100 steps)

## f. Trajectory

| step | validation_kl | train_kl_window_mean | active_count | kept_overlap_with_topk | correction_recon_change_from_start | output_share_from_bypass |
|---|---|---|---|---|---|---|
| 0 | 0.121 | - | 25800 | 0.779 | 0 | 0 |
| 10 | 0.112 | 0.117 | 25800 | 0.779 | 0.0131 | 0.000229 |
| 20 | 0.106 | 0.108 | 25800 | 0.779 | 0.0391 | 0.000722 |
| 40 | 0.0977 | 0.0981 | 25800 | 0.779 | 0.0935 | 0.00158 |
| 60 | 0.0948 | 0.0951 | 25800 | 0.779 | 0.156 | 0.00229 |
| 120 | 0.0869 | 0.0844 | 25800 | 0.779 | 0.378 | 0.00403 |
| 220 | 0.0834 | 0.0855 | 25800 | 0.779 | 0.640 | 0.00551 |
| 420 | 0.0828 | 0.0840 | 25800 | 0.779 | 0.955 | 0.00709 |
| 800 | 0.0805 | 0.0818 | 25800 | 0.779 | 1.34 | 0.00873 |
| 1450 | 0.0802 | 0.0782 | 25800 | 0.779 | 1.74 | 0.0104 |
| 2700 | 0.0766 | 0.0773 | 25800 | 0.779 | 2.09 | 0.0118 |
| 5000 | 0.0722 | 0.0732 | 25800 | 0.779 | 2.19 | 0.0123 |

Units: validation_kl (nats; lower is better); train_kl_window_mean (nats; lower is better); active_count (neurons per token); kept_overlap_with_topk (fraction 0 to 1); correction_recon_change_from_start (norm); output_share_from_bypass (fraction 0 to 1).

## g. Per layer (final values; layers numbered from 0)

| layer | active_count | output_share_from_kept_neurons | output_share_from_bypass | output_share_from_offset | single_layer_kl | correction_recon_change_from_start | correction_skip_norm |
|---|---|---|---|---|---|---|---|
| 0 | 1220 | 0.697 | 0.0646 | 0.238 | 0.0104 | 0.368 | 0.342 |
| 1 | 1130 | 0.608 | 0.0545 | 0.337 | 0.00861 | 0.373 | 0.342 |
| 2 | 1280 | 0.683 | 0.0508 | 0.266 | 0.00749 | 0.380 | 0.341 |
| 3 | 1320 | 0.696 | 0.0432 | 0.261 | 0.00618 | 0.380 | 0.353 |
| 4 | 1330 | 0.754 | 0.0446 | 0.202 | 0.00588 | 0.377 | 0.356 |
| 5 | 1350 | 0.781 | 0.0421 | 0.177 | 0.00450 | 0.371 | 0.345 |
| 6 | 1290 | 0.824 | 0.0434 | 0.132 | 0.00408 | 0.387 | 0.358 |
| 7 | 1190 | 0.801 | 0.0420 | 0.157 | 0.00353 | 0.386 | 0.365 |
| 8 | 1090 | 0.798 | 0.0444 | 0.158 | 0.00341 | 0.397 | 0.372 |
| 9 | 1050 | 0.758 | 0.0419 | 0.200 | 0.00354 | 0.396 | 0.384 |
| 10 | 984 | 0.696 | 0.0372 | 0.267 | 0.00326 | 0.390 | 0.389 |
| 11 | 976 | 0.782 | 0.0372 | 0.181 | 0.00279 | 0.400 | 0.387 |
| 12 | 949 | 0.768 | 0.0398 | 0.192 | 0.00273 | 0.406 | 0.391 |
| 13 | 850 | 0.775 | 0.0417 | 0.184 | 0.00269 | 0.411 | 0.400 |
| 14 | 833 | 0.781 | 0.0391 | 0.180 | 0.00253 | 0.413 | 0.412 |
| 15 | 847 | 0.738 | 0.0388 | 0.223 | 0.00263 | 0.418 | 0.422 |
| 16 | 948 | 0.807 | 0.0253 | 0.168 | 0.00239 | 0.416 | 0.435 |
| 17 | 798 | 0.759 | 0.0254 | 0.215 | 0.00236 | 0.447 | 0.451 |
| 18 | 806 | 0.768 | 0.0229 | 0.209 | 0.00239 | 0.446 | 0.466 |
| 19 | 867 | 0.756 | 0.0160 | 0.228 | 0.00232 | 0.443 | 0.475 |
| 20 | 789 | 0.703 | 0.0136 | 0.284 | 0.00226 | 0.443 | 0.488 |
| 21 | 730 | 0.660 | 0.0100 | 0.330 | 0.00213 | 0.453 | 0.493 |
| 22 | 611 | 0.613 | 0.00888 | 0.378 | 0.00216 | 0.452 | 0.499 |
| 23 | 535 | 0.638 | 0.00859 | 0.353 | 0.00235 | 0.456 | 0.501 |
| 24 | 508 | 0.583 | 0.00703 | 0.410 | 0.00255 | 0.453 | 0.503 |
| 25 | 516 | 0.626 | 0.00659 | 0.368 | 0.00264 | 0.456 | 0.509 |
| 26 | 608 | 0.634 | 0.00560 | 0.361 | 0.00290 | 0.460 | 0.519 |
| 27 | 404 | 0.371 | 0.00178 | 0.627 | 0.00217 | 0.370 | 0.509 |

## h. Anomalies

- none flagged
