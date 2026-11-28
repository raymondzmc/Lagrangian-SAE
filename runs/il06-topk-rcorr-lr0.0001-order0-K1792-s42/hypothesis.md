---
parent: il06-topk-rcorr-lr0.0001-K1792-s42
change: the data order is 0 in place of 42 (the calibration batches change with it); the seed stays 42
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check B1, noise from the data order alone.

## Predictions

- validation and test KL within 3% of the reference: the three seeds of 26 Nov, which changed seed and order together, had a standard deviation of 1.4% at 5% and 0.3% at 1%
