---
parent: il06-joint-cut-thr0.005-fresh-b1-K1792-s42
change: 32 neurons a layer on average (K = 896) in place of 64
baseline: il06-topk-rcorr-fresh-b1-lr0.0001-K896-s42
mask_alone: none
previous_best: il06-joint-fresh-b1-lr0.0001-K896-s42
---
## Hypothesis

Done asks that the method be not worse on average at 32 a layer. The old joint arm is 14.7% below the baseline there.

## Predictions

- below the baseline (0.5481)
- at 32 a layer the gain over the old arm (0.4677) is smaller than at 64; at 256 larger
- the count ends within 1% of K
