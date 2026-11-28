---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: 256 neurons a layer on average (K = 7168) in place of 64
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K7168-s42
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K7168-s42
---
## Hypothesis

Done asks that the method be not worse on average at 256 a layer. The old joint arm is 4.2% below the baseline there.

## Predictions

- below the baseline (0.2612)
- more than 4.3% below the old joint arm (0.2502), whose lead is only 4.2% here
- the count ends within 1% of K
