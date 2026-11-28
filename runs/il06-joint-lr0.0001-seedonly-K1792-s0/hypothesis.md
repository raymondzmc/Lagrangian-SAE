---
parent: il06-joint-lr0.0001-K1792-s42
change: the seed is 0 in place of 42; the data order stays 42
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: il06-mask-thr0.1-K1792-s42
previous_best: none
---
## Hypothesis

Set-up check B1 for the joint arm, noise from the seed alone. The thresholds start from calibration, not from random numbers, so the seed should matter as little as for the baseline; but the thresholds' discrete decisions can amplify a floating-point difference.

## Predictions

- validation and test KL within 2% of the joint reference; more than for the baseline (0.5%)
