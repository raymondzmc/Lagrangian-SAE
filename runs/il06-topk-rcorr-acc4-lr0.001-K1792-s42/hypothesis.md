---
parent: il06-topk-rcorr-acc4-lr0.0003-K1792-s42
change: the correction's rate is 1e-3 in place of 3e-4, at 32 contexts an update
baseline: il06-topk-rcorr-lr0.0001-K1792-s42
mask_alone: il06-mask-thr0.1-K1792-s42
previous_best: none
---
## Hypothesis

B3's one further run. At 32 contexts an update the best of the three rates was the highest (0.4489 at 3e-4), so the grid is extended by one value on that side before the level is settled. 8 contexts an update is at 0.4345.

## Predictions

- worse than 3e-4: at 8 contexts an update 3e-4 was already 7.7% worse than 1e-4
- if it is more than 4.3% below 0.4345 (under 0.416), the larger batch is the better level and B4 is run again at it; otherwise 8 contexts an update stands
