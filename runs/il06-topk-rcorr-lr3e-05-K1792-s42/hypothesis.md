---
parent: il06-topk-rcorr-lr0.0001-K1792-s42
change: the correction's rate is 3e-05 in place of 1e-4
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: none
previous_best: none
---
## Hypothesis

Set-up check B3: the three-value grid at 8 contexts an update.

## Predictions

- worse than 1e-4: at 5% a rate of 1e-5 was 13% worse than 1e-4
- if this rate is the best of the three, the grid is extended by one value on its side before a level is chosen
